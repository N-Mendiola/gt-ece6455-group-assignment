"""ECE 6455 helper. Import this file and do not edit it.

What you call:
  required_runs()     the run plan, {run_id: (hidden layers, epochs)}
  make_mlp()          a fully connected network
  RunLog              the record of your training runs
  train_resumable()   trains, saves after every epoch, and resumes after a disconnect
  predict()           predictions from a trained network
  save_bundle()       saves a final model in the required format
  predict_bundle()    predictions from a saved model file
  write_results()     writes results.csv
  make_submission()   Assignment 1: checks your files and builds the one zip you upload
  make_group_submission()  Assignment 2: the same for the group
"""
import csv, datetime, hashlib, json, os, platform, zipfile
import time
import numpy as np
import torch
import torch.nn as nn

ACTIVATIONS = {'relu': nn.ReLU, 'tanh': nn.Tanh, 'sigmoid': nn.Sigmoid}
S_NET, M_NET, L_NET = [128, 128], [512, 512, 512], [1024, 1024, 1024, 512]
RESULT_NAMES = ['p1_a', 'p1_yhat', 'p1_dL_dw1', 'p1_dL_dw2', 'p1_slope', 'p1_lr_limit', 'p2_outlier_direction',
                'p2_outlier_rate', 'p3_always_pass_acc', 'p3_t_theory', 'p4_s2_E', 'p5_leak_column', 'p6_noise_floor',
                'p6_drift_kind']


def required_runs():
    """The required run plan: {run_id: (hidden layers, epochs)}. Use these run_id names exactly."""
    r = {f'P2_arch_{k}_s0': (v, 24) for k, v in [('S', S_NET), ('M', M_NET), ('L', L_NET)]}
    r.update({f'P2_deep_{a}': ([128] * 10, 8) for a in ['sigmoid', 'tanh', 'relu']})
    r.update({f'P2_loss_{a}': (M_NET, 16) for a in ['mse', 'mae', 'huber']})
    r['P2_asym'] = (M_NET, 16)
    r.update({f'P3_{a}': (M_NET, 16) for a in ['plain', 'weighted', 'oversampled']})
    r.update({f'P4_cap_{k}_s{s}': (v, 24) for k, v in [('S', S_NET), ('M', M_NET), ('L', L_NET)] for s in [1, 2]})
    r.update({f'P4_lc_M_{p}pct': (M_NET, 24) for p in [1, 3, 10, 30, 100]})
    r.update({f'P4_reg_L_{a}': (L_NET, 24) for a in ['dropout_0.2', 'weight_decay_0.01']})
    r['P5_with_leak_col'] = (M_NET, 16)
    r.update({f'P5_{a}_r{i}': (M_NET, 16) for a in ['random', 'lot', 'time'] for i in range(3)})
    for f in range(5):
        r[f'P6_fold{f}_S'] = (S_NET, 16)
        r[f'P6_fold{f}_M'] = (M_NET, 16)
    r.update({f'P6_ens_{i}': (M_NET, 24) for i in range(5)})
    return r


def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device():
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def make_mlp(n_in, hidden, n_out=1, activation='relu', dropout=0.0):
    """A fully connected network: n_in inputs, one hidden layer per entry of hidden, n_out outputs."""
    layers, size = [], n_in
    for h in hidden:
        layers += [nn.Linear(size, h), ACTIVATIONS[activation]()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        size = h
    layers.append(nn.Linear(size, n_out))
    return nn.Sequential(*layers)


def _fingerprint(path, n_bytes=1_000_000):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read(n_bytes))
    return f'{h.hexdigest()[:16]}-{os.path.getsize(path)}'


class RunLog:
    """Record of training runs, kept as run_log.jsonl in your work folder. Never edit or delete it.

    step      : your process step name, as in your data file names
    data_file : the training data file you use
    folder    : your work folder on Google Drive. Checkpoints and the log go here.
    """

    def __init__(self, step, data_file, folder):
        self.step, self.folder = step, folder
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, 'run_log.jsonl')
        self.fingerprint = _fingerprint(data_file)

    def _records(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path) as f:
            return [json.loads(l) for l in f if l.strip()]

    def done(self, run_id):
        """The record of a finished run, or None."""
        return next((r for r in self._records() if r['run_id'] == run_id), None)

    def add(self, rec):
        rec.update(step=self.step, data=self.fingerprint, torch=torch.__version__, python=platform.python_version())
        recs = self._records()
        prev = recs[-1]['chain'] if recs else 'start'
        rec['chain'] = hashlib.sha256((prev + json.dumps(rec, sort_keys=True)).encode()).hexdigest()[:16]
        with open(self.path, 'a') as f:
            f.write(json.dumps(rec) + '\n')


def train_resumable(run_id, problem, model, X_tr, y_tr, X_va, y_va, log, loss_fn=None, epochs=20,
                    batch_size=256, lr=1e-3, weight_decay=0.0, seed=0, sample_weights=None, notes=''):
    """Train one model with AdamW, and log it. Safe to rerun after a disconnect: it continues from the last epoch.

    run_id   : a unique name. Required runs must use the names in required_runs().
    problem  : a short label, such as 'P2'
    X_tr, y_tr, X_va, y_va : float tensors. y has shape (n, 1), or (n, k) for k outputs.
    loss_fn  : any loss taking (model output, y). Default is mean squared error.
    sample_weights : optional tensor with one weight per training row, for oversampling
    Returns (model, history), where history has lists 'train' and 'val' with one loss per epoch.
    A finished run is reloaded from disk, not trained again.
    """
    dev = device()
    ckpt = os.path.join(log.folder, f'{run_id}.ckpt.pt')
    rec = log.done(run_id)
    loss_fn = loss_fn or nn.MSELoss()
    model = model.to(dev)
    if rec is not None and os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True)['model'])
        model.eval()
        return model, rec['history']

    set_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = {'train': [], 'val': []}
    start_epoch, spent = 0, 0.0
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(c['model'])
        optimizer.load_state_dict(c['optimizer'])
        history, start_epoch, spent, started = c['history'], c['epoch'] + 1, c['spent'], c['started']
        print(f'{run_id}: resuming at epoch {start_epoch}')

    X_d, y_d = X_tr.to(dev), y_tr.to(dev)
    n = len(X_tr)
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        running, seen = 0.0, 0
        g = torch.Generator().manual_seed(seed * 1000 + epoch)      # the same batches after a resume
        order = (torch.randperm(n, generator=g) if sample_weights is None
                 else torch.multinomial(sample_weights, n, replacement=True, generator=g))
        for idx in order.split(batch_size):
            idx = idx.to(dev)
            xb, yb = X_d[idx], y_d[idx]
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)
            seen += len(xb)
        model.eval()
        with torch.no_grad():
            vals = [loss_fn(model(xv.to(dev)), yv.to(dev)).item() * len(xv)
                    for xv, yv in zip(X_va.split(8192), y_va.split(8192))]
        history['train'].append(running / seen)
        history['val'].append(sum(vals) / len(X_va))
        spent += time.time() - t0
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'history': history,
                    'epoch': epoch, 'spent': spent, 'started': started}, ckpt)
    model.eval()
    log.add({'run_id': run_id, 'problem': problem, 'epochs': epochs, 'batch_size': batch_size, 'lr': lr,
             'weight_decay': weight_decay, 'seed': seed, 'n_train': len(X_tr),
             'parameters': sum(p.numel() for p in model.parameters()), 'device': dev,
             'started': started, 'finished': datetime.datetime.now(datetime.timezone.utc).isoformat(),
             'train_seconds': round(spent, 1), 'notes': notes, 'history': history})
    print(f"{run_id}: done in {spent / 60:.1f} min, final val {history['val'][-1]:.5f}")
    return model, history


def predict(model, X, batch_size=8192):
    """Network output for a float tensor X, as a numpy array."""
    dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        out = [model(x.to(dev)).cpu() for x in X.split(batch_size)]
    return torch.cat(out).numpy()


def save_bundle(path, model, hidden, activation, dropout, features, x_mean, x_std, y_mean=0.0, y_std=1.0,
                kind='regressor'):
    """Save a final model with everything needed to use it on raw data.

    hidden, activation, dropout : as given to make_mlp. The network must have one output.
    features      : the list of input column names, in order
    x_mean, x_std : the input scaling, one value per feature, from training lots
    y_mean, y_std : the target scaling, so that a prediction is y_mean + y_std * output
    kind          : 'regressor', or 'classifier' when the output is a logit
    """
    torch.save({'kind': kind, 'hidden': [int(h) for h in hidden], 'activation': activation, 'dropout': float(dropout),
                'features': list(features), 'x_mean': torch.tensor(np.asarray(x_mean, dtype=np.float32)),
                'x_std': torch.tensor(np.asarray(x_std, dtype=np.float32)), 'y_mean': float(y_mean),
                'y_std': float(y_std), 'state_dict': {k: v.cpu() for k, v in model.state_dict().items()}}, path)


def load_bundle(path):
    """Load a saved model. Only numbers are read, so no code in the file is run. Returns (model, bundle)."""
    b = torch.load(path, map_location='cpu', weights_only=True)
    model = make_mlp(len(b['features']), b['hidden'], 1, b['activation'], b['dropout'])
    model.load_state_dict(b['state_dict'])
    model.eval()
    return model, b


def predict_bundle(path, df):
    """Predict from a pandas table that has the model's feature columns, in raw units.
    Missing values are filled with the training mean. Returns targets for a regressor, probabilities for a classifier."""
    model, b = load_bundle(path)
    x = torch.tensor(df[b['features']].values.astype(np.float32))
    x = torch.nan_to_num((x - b['x_mean']) / b['x_std'], nan=0.0)
    out = predict(model, x).ravel()
    if b['kind'] == 'regressor':
        return out * b['y_std'] + b['y_mean']
    return 1 / (1 + np.exp(-out))


def write_results(path, results):
    """Write a results file with one 'key,value' row for each entry of the dictionary results."""
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['key', 'value'])
        for k, v in results.items():
            w.writerow([k, v])


def _check_notebook(path, problems):
    if not path.endswith('.ipynb') or not os.path.exists(path):
        problems.append(f'notebook not found: {path}')
        return
    nb = json.load(open(path))
    code = [c for c in nb['cells'] if c['cell_type'] == 'code']
    shown = sum(bool(c.get('outputs')) for c in code)
    print(f'notebook: {shown} of {len(code)} code cells have saved outputs')
    if code and shown < len(code) / 2:
        problems.append('most code cells have no saved outputs. Run all cells, save, then try again')
    text = ' '.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'markdown').lower()
    if 'ai use' not in text:
        problems.append('no "AI use" section found in a text cell')


def _check_table(path, cols, n_rows, problems):
    import pandas as pd
    if not os.path.exists(path):
        return
    d = pd.read_csv(path)
    gone = [c for c in cols if c not in d.columns]
    if gone:
        problems.append(f'{os.path.basename(path)} is missing columns {gone}')
    elif d[cols].isna().any().any() or len(d) != n_rows:
        problems.append(f'{os.path.basename(path)} needs {n_rows} complete rows; it has {int(d[cols].notna().all(axis=1).sum())}')


def _build_zip(out, files, problems, force):
    if problems:
        print('\nProblems:\n  ' + '\n  '.join(problems))
        if not force:
            print('Not built. Fix these, or use force=True to build anyway.')
            return None
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for arc, src in files.items():
            z.write(src, arc)
    print(f'\nBuilt {out}. Upload this one file.')
    return out


def make_submission(step, folder, notebook, force=False):
    """Assignment 1. Check your files and build Assignment1_<step>_submission.zip in your work folder.

    step     : your process step name, as in your data file names
    folder   : your work folder, which holds run_log.jsonl and the files below
    notebook : path to your saved notebook (.ipynb), with outputs
    """
    files = {'run_log.jsonl': 'run_log.jsonl', 'results.csv': 'results.csv',
             f'{step}_blind_predictions.csv': f'{step}_blind_predictions.csv',
             f'{step}_regressor.pt': f'{step}_regressor.pt', f'{step}_classifier.pt': f'{step}_classifier.pt'}
    files = {k: os.path.join(folder, v) for k, v in files.items()}
    problems = [f'missing {k}' for k, v in files.items() if not os.path.exists(v)]
    for k in [f'{step}_regressor.pt', f'{step}_classifier.pt']:
        if os.path.exists(files[k]):
            try:
                _, b = load_bundle(files[k])
                want = 'regressor' if k.endswith('regressor.pt') else 'classifier'
                if b['kind'] != want:
                    problems.append(f'{k} was saved with kind={b["kind"]!r}, not {want!r}')
            except Exception as e:
                problems.append(f'{k} does not load: {e}')
    _check_table(files[f'{step}_blind_predictions.csv'], ['wafer_id', 'y_pred', 'y_lo90', 'y_hi90', 'fail_prob'],
                 20000, problems)
    if os.path.exists(files['results.csv']):
        with open(files['results.csv']) as f:
            have = {r[0] for r in csv.reader(f)}
        gone = [n for n in RESULT_NAMES if n not in have]
        if gone:
            problems.append('results.csv is missing ' + ', '.join(gone))
    if os.path.exists(files['run_log.jsonl']):
        with open(files['run_log.jsonl']) as f:
            logged = {json.loads(l)['run_id']: json.loads(l) for l in f if l.strip()}
        plan = required_runs()
        absent = [k for k in plan if k not in logged]
        wrong = [k for k, (_, e) in plan.items() if k in logged and logged[k]['epochs'] != e]
        print(f'run log: {len(plan) - len(absent)} of {len(plan)} required runs')
        if absent:
            problems.append('required runs not logged: ' + ', '.join(absent))
        if wrong:
            problems.append('required runs with the wrong number of epochs: ' + ', '.join(wrong))
    _check_notebook(notebook, problems)
    files[f'{step}_assignment1.ipynb'] = notebook
    return _build_zip(os.path.join(folder, f'Assignment1_{step}_submission.zip'), files, problems, force)


def make_group_submission(folder, notebook, regressors, force=False):
    """Assignment 2. Check the group's files and build Assignment2_group_submission.zip in the folder.

    folder     : the group work folder, which holds run_log.jsonl, group_results.csv and group_blind_predictions.csv
    notebook   : path to the saved group notebook (.ipynb), with outputs
    regressors : the three step regressors you used, as {'deposition': path, 'etch': path, 'cmp': path}
    """
    files = {n: os.path.join(folder, n) for n in ['run_log.jsonl', 'group_results.csv', 'group_blind_predictions.csv']}
    problems = [f'missing {k}' for k, v in files.items() if not os.path.exists(v)]
    for st in ['deposition', 'etch', 'cmp']:
        p = regressors.get(st)
        try:
            _, b = load_bundle(p)
            if b['kind'] != 'regressor':
                problems.append(f'the {st} model is not a regressor')
            files[f'{st}_regressor_used.pt'] = p
        except Exception as e:
            problems.append(f'the {st} regressor does not load: {e}')
    _check_table(files['group_blind_predictions.csv'], ['wafer_id', 'final_param_pred', 'final_fail_prob'], 20000,
                 problems)
    _check_notebook(notebook, problems)
    files['group_assignment2.ipynb'] = notebook
    return _build_zip(os.path.join(folder, 'Assignment2_group_submission.zip'), files, problems, force)
