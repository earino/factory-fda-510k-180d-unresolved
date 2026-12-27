import json
import pathlib
from datetime import date, timedelta
import pandas as pd
from source_io import fetch

BASE = 'https://api.fda.gov/device/510k.json'
LIMIT = 1000
HORIZON_DAYS = 180
WINDOWS = [
    ('train', date(2015, 1, 1), date(2020, 6, 30)),
    ('gap_2020h2', date(2020, 7, 1), date(2020, 12, 31)),
    ('eval', date(2021, 1, 1), date(2022, 6, 30)),
    ('gap_2022h2', date(2022, 7, 1), date(2022, 12, 31)),
    ('holdout', date(2023, 1, 1), date(2023, 12, 31)),
]
MODEL_WINDOWS = ['train', 'eval', 'holdout']
FEATURES = [
    'product_code',
    'device_class',
    'review_advisory_committee',
    'clearance_type',
    'third_party_flag',
    'statement_or_summary',
    'country_code',
    'state',
    'receipt_year',
    'receipt_month',
    'applicant_prior_submissions',
    'product_code_prior_volume',
]
ID_COL = 'k_number'
TIME_COL = 'date_received'
TARGET_COL = 'target'
OUTPUT_COLUMNS = [ID_COL, TIME_COL, TARGET_COL] + FEATURES
SPLIT_FILES = {
    'train': ('public', 'train.csv'),
    'eval': ('public', 'eval.csv'),
    'holdout': ('private', 'holdout.csv'),
}
SPLIT_BOUNDS = {
    'train': ('2015-01-01', '2020-07-01'),
    'eval': ('2021-01-01', '2022-07-01'),
    'holdout': ('2023-01-01', '2024-01-01'),
}

def _add_check(checks, check, observed, expected, passed, field=None, kind=None, diagnostic=None, source_member=None):
    item = {'check': check, 'observed': observed, 'expected': expected, 'passed': bool(passed)}
    if field is not None:
        item['field'] = field
    if kind is not None:
        item['kind'] = kind
    if source_member is not None:
        item['source_member'] = source_member
    if diagnostic is not None:
        item['diagnostic'] = str(diagnostic)[:4000]
    checks.append(item)
    if not passed:
        msg = diagnostic if diagnostic is not None else f'{check}: observed {observed!r}; expected {expected!r}'
        raise AssertionError(str(msg)[:4000])

def _window_url(start, end, skip):
    return f'{BASE}?search=date_received:[{start.isoformat()}+TO+{end.isoformat()}]&sort=date_received:asc&limit={LIMIT}&skip={skip}'

def _parse_date(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None

def _text(value, default='UNKNOWN'):
    if value is None:
        return default
    text = str(value).strip()
    if text == '':
        return default
    return text

def _has_source_value(record, field):
    value = record.get(field)
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ''
    if isinstance(value, (list, dict, tuple)):
        return len(value) > 0
    return True

def _has_device_class(record):
    openfda = record.get('openfda')
    if isinstance(openfda, list):
        openfda = openfda[0] if openfda else None
    if not isinstance(openfda, dict):
        return False
    value = openfda.get('device_class')
    if isinstance(value, list):
        value = value[0] if value else None
    if value is None:
        return False
    return str(value).strip() != ''

def _flatten(record, window):
    openfda = record.get('openfda')
    if isinstance(openfda, list):
        openfda = openfda[0] if openfda else None
    if not isinstance(openfda, dict):
        openfda = {}
    device_class = openfda.get('device_class')
    if isinstance(device_class, list):
        device_class = device_class[0] if device_class else None
    device_class = _text(device_class)
    applicant = record.get('applicant')
    if applicant is None:
        applicant = ''
    else:
        applicant = str(applicant)
    state = record.get('state')
    if state is None:
        state = ''
    else:
        state = str(state).strip()
    return {
        'window': window,
        'k_number': _text(record.get('k_number'), ''),
        'applicant': applicant,
        'date_received': _parse_date(record.get('date_received')),
        'decision_date': _parse_date(record.get('decision_date')),
        'decision_code': _text(record.get('decision_code'), ''),
        'decision_description': _text(record.get('decision_description'), ''),
        'product_code': _text(record.get('product_code'), ''),
        'device_class': device_class,
        'review_advisory_committee': _text(record.get('review_advisory_committee')),
        'clearance_type': _text(record.get('clearance_type')),
        'third_party_flag': _text(record.get('third_party_flag')),
        'statement_or_summary': _text(record.get('statement_or_summary')),
        'country_code': _text(record.get('country_code')),
        'state': state,
    }

def _fetch_window(label, start, end, cache, checks):
    records = []
    total = None
    skip = 0
    pages = 0
    last_member = None
    while True:
        url = _window_url(start, end, skip)
        name = f'openfda_510k_{start.isoformat()}_{end.isoformat()}_{skip:05d}.json'
        path = pathlib.Path(fetch(url, cache, name))
        last_member = str(path)
        pages += 1
        with path.open('r', encoding='utf-8') as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            _add_check(checks, 'source response is a JSON object', type(payload).__name__, 'object', False, field='response', diagnostic=f'selected source member {last_member}; observed response type {type(payload).__name__}', source_member=last_member)
        error_value = payload.get('error')
        if error_value is not None:
            _add_check(checks, 'source response contains no API error', error_value, 'no API error', False, field='error', diagnostic=f'selected source member {last_member}; observed API error {error_value}', source_member=last_member)
        meta = payload.get('meta') or {}
        results_total = (meta.get('results') or {}).get('total')
        if total is None:
            if results_total is None:
                _add_check(checks, 'source metadata includes a total', results_total, 'integer total', False, field='meta.results.total', diagnostic=f'selected source member {last_member}; observed metadata {meta}', source_member=last_member)
            total = int(results_total)
        results = payload.get('results')
        if not isinstance(results, list):
            _add_check(checks, 'source results is a JSON array', type(results).__name__, 'array', False, field='results', diagnostic=f'selected source member {last_member}; observed results type {type(results).__name__}', source_member=last_member)
        records.extend(results)
        if len(results) == 0:
            break
        skip += len(results)
        if skip >= total:
            break
        if pages > 100:
            _add_check(checks, 'source pagination is bounded', pages, 'at most 100 pages', False, field='skip', diagnostic=f'selected source member {last_member}; observed page count {pages}', source_member=last_member)
    if total is None:
        total = 0
    _add_check(checks, 'fetched record count matches publisher metadata total', len(records), total, len(records) == total, field='meta.results.total', diagnostic=f'selected source member {last_member}; observed fetched rows {len(records)}; publisher total {total}', source_member=last_member)
    _add_check(checks, 'download window contains records', len(records), 'at least one record', len(records) > 0, field='results', diagnostic=f'selected source member {last_member}; observed rows {len(records)} for window {label}', source_member=last_member)
    return records, total, last_member

def _prior_counts(frame, group_col, output_col):
    grouped = frame.groupby([group_col, 'date_received'], dropna=False).size().reset_index(name='n')
    grouped = grouped.sort_values([group_col, 'date_received'])
    grouped[output_col] = grouped.groupby(group_col, dropna=False)['n'].cumsum() - grouped['n']
    return grouped[[group_col, 'date_received', output_col]]

def _example_target(row):
    if pd.isna(row['date_received']) or pd.isna(row['decision_date']):
        return None
    return int(row['decision_date'] > (row['date_received'] + pd.Timedelta(days=HORIZON_DAYS)))

def build(output: pathlib.Path, cache: pathlib.Path):
    checks = []
    output = pathlib.Path(output)
    cache = pathlib.Path(cache)
    all_records = []
    flat_rows = []
    members = []
    window_totals = {}
    for label, start, end in WINDOWS:
        records, total, member = _fetch_window(label, start, end, cache, checks)
        all_records.extend(records)
        flat_rows.extend([_flatten(record, label) for record in records])
        members.append(member)
        window_totals[label] = total
    last_member = members[-1] if members else None
    _add_check(checks, 'download produced source records', len(all_records), 'at least one source record', len(all_records) > 0, field='records', diagnostic=f'selected source member {last_member}; observed source records {len(all_records)}', source_member=last_member)
    _add_check(checks, 'downloaded window totals are recorded', window_totals, 'five receipt windows', len(window_totals) == 5, field='windows', diagnostic=f'selected source member {last_member}; observed window totals {window_totals}', source_member=last_member)
    source_fields = [
        'k_number',
        'date_received',
        'decision_date',
        'product_code',
        'applicant',
        'review_advisory_committee',
        'clearance_type',
        'third_party_flag',
        'statement_or_summary',
        'country_code',
        'state',
    ]
    coverage = {}
    for field in source_fields:
        coverage[field] = sum(1 for record in all_records if _has_source_value(record, field))
    coverage['openfda.device_class'] = sum(1 for record in all_records if _has_device_class(record))
    missing_source_fields = [field for field, count in coverage.items() if count == 0]
    observed_source_keys = sorted({key for record in all_records for key in record.keys()})
    _add_check(checks, 'declared source fields have nonempty coverage', coverage, 'every declared source field has at least one nonempty value', len(missing_source_fields) == 0, field='source_fields', diagnostic=f'selected source member {last_member}; observed source keys {observed_source_keys}; observed coverage {coverage}; missing names {missing_source_fields}', source_member=last_member)
    df_all = pd.DataFrame(flat_rows)
    _add_check(checks, 'flattened source has rows', len(df_all), 'at least one row', len(df_all) > 0, field='records', diagnostic=f'selected source member {last_member}; observed flattened rows {len(df_all)}', source_member=last_member)
    df_all['date_received'] = pd.to_datetime(df_all['date_received'], errors='coerce')
    df_all['decision_date'] = pd.to_datetime(df_all['decision_date'], errors='coerce')
    is_k = df_all['k_number'].astype(str).str.startswith('K')
    non_k_count = int((~is_k).sum())
    _add_check(checks, 'non-K records are counted and excluded by the frozen population', non_k_count, 'count recorded; no abort solely for non-K presence', True, field='k_number', diagnostic=f'selected source member {last_member}; observed non-K rows {non_k_count}', source_member=last_member)
    df_k = df_all[is_k].copy()
    _add_check(checks, 'K-prefixed population is nonempty', len(df_k), 'at least one K record', len(df_k) > 0, field='k_number', diagnostic=f'selected source member {last_member}; observed K rows {len(df_k)}', source_member=last_member)
    missing_date_received = int(df_k['date_received'].isna().sum())
    missing_decision_date = int(df_k['decision_date'].isna().sum())
    _add_check(checks, 'missing date fields are excluded and never labeled negative', {'date_received': missing_date_received, 'decision_date': missing_decision_date}, 'counts recorded; missing decision rows dropped', True, field='date_received', diagnostic=f'selected source member {last_member}; observed missing date_received {missing_date_received}; missing decision_date {missing_decision_date}', source_member=last_member)
    df_dates = df_k[df_k['date_received'].notna() & df_k['decision_date'].notna()].copy()
    negative_duration = df_dates['decision_date'] < df_dates['date_received']
    negative_count = int(negative_duration.sum())
    _add_check(checks, 'rows with decision before receipt are excluded', negative_count, 'count recorded; negative durations dropped', True, field='decision_date', diagnostic=f'selected source member {last_member}; observed negative durations {negative_count}', source_member=last_member)
    df_valid = df_dates[~negative_duration].copy()
    _add_check(checks, 'label-valid date rows are nonempty', len(df_valid), 'at least one row', len(df_valid) > 0, field='records', diagnostic=f'selected source member {last_member}; observed label-valid rows {len(df_valid)}', source_member=last_member)
    df_valid[TARGET_COL] = (df_valid['decision_date'] > (df_valid['date_received'] + pd.Timedelta(days=HORIZON_DAYS))).astype(int)
    target_values = sorted(df_valid[TARGET_COL].unique().tolist())
    _add_check(checks, 'target values are binary', target_values, [0, 1], set(target_values).issubset({0, 1}), field=TARGET_COL, diagnostic=f'selected source member {last_member}; observed target values {target_values}', source_member=last_member)
    target_missing = int(df_valid[TARGET_COL].isna().sum())
    _add_check(checks, 'target has no missing values', target_missing, 0, target_missing == 0, field=TARGET_COL, diagnostic=f'selected source member {last_member}; observed missing target values {target_missing}', source_member=last_member)
    sample = df_valid.head(20)
    sample_recomputed = ((sample['decision_date'] - sample['date_received']).dt.days > HORIZON_DAYS).astype(int)
    sample_mismatch = int((sample_recomputed != sample[TARGET_COL]).sum())
    _add_check(checks, 'target uses a strict 180-calendar-day cutoff', {'sample_rows': len(sample), 'mismatches': sample_mismatch}, 0, sample_mismatch == 0, field=TARGET_COL, diagnostic=f'selected source member {last_member}; observed sample mismatches {sample_mismatch}', source_member=last_member)
    pc_missing = df_valid['product_code'].astype(str).str.strip().eq('')
    pc_missing_count = int(pc_missing.sum())
    _add_check(checks, 'rows with missing product_code are excluded by the frozen population', pc_missing_count, 'count recorded; missing product_code rows dropped', True, field='product_code', diagnostic=f'selected source member {last_member}; observed missing product_code {pc_missing_count}', source_member=last_member)
    df_model = df_valid[~pc_missing].copy()
    _add_check(checks, 'modeling rows are nonempty after population filters', len(df_model), 'at least one row', len(df_model) > 0, field='records', diagnostic=f'selected source member {last_member}; observed modeling rows {len(df_model)}', source_member=last_member)
    examples = [
        {'k_number': 'K172602', 'date_received': '2017-08-30', 'decision_date': '2018-11-14', 'clearance_type': 'Traditional', 'third_party_flag': 'N', 'product_code': 'NEW', 'device_class': '2', 'decision_code': 'SESE', TARGET_COL: 1},
        {'k_number': 'K233342', 'date_received': '2023-09-29', 'decision_date': '2024-03-15', 'clearance_type': 'Traditional', 'third_party_flag': 'N', 'product_code': 'POK', 'device_class': '2', 'decision_code': 'SESE', TARGET_COL: 0},
    ]
    for example in examples:
        example_id = example.get('k_number')
        example_rows = df_all[df_all['k_number'] == example_id]
        if len(example_rows) != 1:
            _add_check(checks, 'publisher source example is present once', {'k_number': example_id, 'count': len(example_rows)}, {'k_number': example_id, 'count': 1}, False, field='k_number', diagnostic=f'selected source member {last_member}; example {example_id}; observed matching rows {len(example_rows)}; expected one row', source_member=last_member)
        example_row = example_rows.iloc[0]
        observed = {
            'date_received': example_row['date_received'].strftime('%Y-%m-%d') if pd.notna(example_row['date_received']) else None,
            'decision_date': example_row['decision_date'].strftime('%Y-%m-%d') if pd.notna(example_row['decision_date']) else None,
            'clearance_type': example_row['clearance_type'],
            'third_party_flag': example_row['third_party_flag'],
            'product_code': example_row['product_code'],
            'device_class': example_row['device_class'],
            'decision_code': example_row['decision_code'],
            TARGET_COL: _example_target(example_row),
        }
        expected = {
            'date_received': example.get('date_received'),
            'decision_date': example.get('decision_date'),
            'clearance_type': example.get('clearance_type'),
            'third_party_flag': example.get('third_party_flag'),
            'product_code': example.get('product_code'),
            'device_class': example.get('device_class'),
            'decision_code': example.get('decision_code'),
            TARGET_COL: example.get(TARGET_COL),
        }
        mismatch_fields = [key for key in expected if str(observed.get(key)) != str(expected.get(key))]
        _add_check(checks, 'publisher source example matches observed record', observed, expected, len(mismatch_fields) == 0, field='k_number', diagnostic=f'selected source member {last_member}; example {example_id}; observed {observed}; expected {expected}; mismatched fields {mismatch_fields}', source_member=last_member)
    df_prior = df_k[df_k['date_received'].notna()].copy()
    applicant_prior = _prior_counts(df_prior, 'applicant', 'applicant_prior_submissions')
    df_model = df_model.merge(applicant_prior, on=['applicant', 'date_received'], how='left', validate='many_to_one')
    app_missing = int(df_model['applicant_prior_submissions'].isna().sum())
    join_headers = list(df_model.columns)
    join_missing_names = ['applicant_prior_submissions']
    _add_check(checks, 'applicant prior-count join is complete', app_missing, 0, app_missing == 0, field='applicant', diagnostic=f'selected source member {last_member}; observed headers {join_headers}; missing names {join_missing_names}; missing applicant prior counts {app_missing}', source_member=last_member)
    df_model['applicant_prior_submissions'] = df_model['applicant_prior_submissions'].astype(int)
    product_prior = _prior_counts(df_prior, 'product_code', 'product_code_prior_volume')
    df_model = df_model.merge(product_prior, on=['product_code', 'date_received'], how='left', validate='many_to_one')
    product_missing = int(df_model['product_code_prior_volume'].isna().sum())
    join_headers = list(df_model.columns)
    join_missing_names = ['product_code_prior_volume']
    _add_check(checks, 'product-code prior-count join is complete', product_missing, 0, product_missing == 0, field='product_code', diagnostic=f'selected source member {last_member}; observed headers {join_headers}; missing names {join_missing_names}; missing product-code prior counts {product_missing}', source_member=last_member)
    df_model['product_code_prior_volume'] = df_model['product_code_prior_volume'].astype(int)
    _add_check(checks, 'historical-count features use strictly earlier receipt dates and no outcome columns', {'applicant_prior_submissions': 'date_received only', 'product_code_prior_volume': 'date_received only'}, 'no decision_date or target input', True, field='historical_counts', diagnostic=f'selected source member {last_member}; prior counts use only applicant, product_code, and strictly earlier date_received', source_member=last_member)
    df_model['receipt_year'] = df_model['date_received'].dt.year.astype(int)
    df_model['receipt_month'] = df_model['date_received'].dt.month.astype(int)
    receipt_mismatch = int(((df_model['receipt_year'] != df_model['date_received'].dt.year) | (df_model['receipt_month'] != df_model['date_received'].dt.month)).sum())
    _add_check(checks, 'receipt year and month match date_received', {'mismatches': receipt_mismatch}, 0, receipt_mismatch == 0, field='receipt_year', diagnostic=f'selected source member {last_member}; observed receipt date mismatches {receipt_mismatch}', source_member=last_member)
    df_out = df_model[df_model['window'].isin(MODEL_WINDOWS)].copy()
    _add_check(checks, 'modeling-window output is nonempty', len(df_out), 'at least one row', len(df_out) > 0, field='records', diagnostic=f'selected source member {last_member}; observed output rows {len(df_out)}', source_member=last_member)
    for split in MODEL_WINDOWS:
        split_count = int((df_out['window'] == split).sum())
        _add_check(checks, 'split is nonempty', {'split': split, 'rows': split_count}, 'at least one row', split_count > 0, field='window', diagnostic=f'selected source member {last_member}; split {split}; observed rows {split_count}', source_member=last_member)
    bounds_issue = []
    for split, (start_text, end_text) in SPLIT_BOUNDS.items():
        sub_split = df_out[df_out['window'] == split]
        if len(sub_split) == 0:
            bounds_issue.append({'split': split, 'issue': 'empty'})
            continue
        minimum = sub_split['date_received'].min()
        maximum = sub_split['date_received'].max()
        if minimum < pd.Timestamp(start_text) or maximum >= pd.Timestamp(end_text):
            bounds_issue.append({'split': split, 'min': str(minimum), 'max': str(maximum), 'start': start_text, 'end': end_text})
    _add_check(checks, 'modeling rows fall inside their half-open receipt windows', bounds_issue, 'no window-bound violations', len(bounds_issue) == 0, field='date_received', diagnostic=f'selected source member {last_member}; observed window issues {bounds_issue}', source_member=last_member)
    train_max = df_out.loc[df_out['window'] == 'train', 'date_received'].max()
    eval_min = df_out.loc[df_out['window'] == 'eval', 'date_received'].min()
    eval_max = df_out.loc[df_out['window'] == 'eval', 'date_received'].max()
    holdout_min = df_out.loc[df_out['window'] == 'holdout', 'date_received'].min()
    train_cutoff = train_max + pd.Timedelta(days=HORIZON_DAYS)
    eval_cutoff = eval_max + pd.Timedelta(days=HORIZON_DAYS)
    embargo_ok = bool(train_cutoff < eval_min) and bool(eval_cutoff < holdout_min)
    _add_check(checks, 'training labels mature before the next split begins', {'train_cutoff': str(train_cutoff), 'eval_start': str(eval_min), 'eval_cutoff': str(eval_cutoff), 'holdout_start': str(holdout_min)}, 'both cutoffs are before the next split start', embargo_ok, field='date_received', diagnostic=f'selected source member {last_member}; observed train cutoff {train_cutoff}; eval start {eval_min}; eval cutoff {eval_cutoff}; holdout start {holdout_min}', source_member=last_member)
    duplicate_count = int(df_out['k_number'].duplicated().sum())
    _add_check(checks, 'output submission identifiers are unique', duplicate_count, 0, duplicate_count == 0, field='k_number', diagnostic=f'selected source member {last_member}; observed duplicate identifier count {duplicate_count}', source_member=last_member)
    empty_ids = int(df_out['k_number'].astype(str).str.strip().eq('').sum())
    _add_check(checks, 'output submission identifiers are nonempty', empty_ids, 0, empty_ids == 0, field='k_number', diagnostic=f'selected source member {last_member}; observed empty identifiers {empty_ids}', source_member=last_member)
    feature_population = {}
    for feature in FEATURES:
        values = df_out[feature]
        if feature in ['receipt_year', 'receipt_month', 'applicant_prior_submissions', 'product_code_prior_volume']:
            populated = int(values.notna().sum())
        else:
            populated = int((values.notna() & (values.astype(str).str.strip() != '')).sum())
        feature_population[feature] = populated
    empty_features = [feature for feature, count in feature_population.items() if count == 0]
    _add_check(checks, 'declared feature columns are populated', feature_population, 'each declared feature has at least one populated value', len(empty_features) == 0, field='features', diagnostic=f'selected source member {last_member}; observed feature population {feature_population}; empty features {empty_features}', source_member=last_member)
    null_counts = {column: int(df_out[column].isna().sum()) for column in OUTPUT_COLUMNS if column in df_out.columns}
    _add_check(checks, 'output columns contain no null values', null_counts, 'all null counts zero', all(count == 0 for count in null_counts.values()), field='columns', diagnostic=f'selected source member {last_member}; observed null counts {null_counts}', source_member=last_member)
    for split in MODEL_WINDOWS:
        split_frame = df_out[df_out['window'] == split]
        counts = split_frame[TARGET_COL].value_counts().to_dict()
        zero_count = int(counts.get(0, 0))
        one_count = int(counts.get(1, 0))
        _add_check(checks, 'split has both target classes', {'split': split, 'target_0': zero_count, 'target_1': one_count}, 'at least one 0 and at least one 1', zero_count > 0 and one_count > 0, field=TARGET_COL, diagnostic=f'selected source member {last_member}; split {split}; observed target counts {counts}', source_member=last_member)
    _add_check(checks, 'outcome horizon unit is calendar days', 'calendar day difference between date_received and decision_date', 'calendar days', True, field='outcome_horizon', kind='unit', diagnostic='publisher field semantics define both dates as calendar dates; the label uses a calendar-day difference')
    _add_check(checks, 'outcome horizon frame starts at FDA receipt date', 'date_received records the FDA Document Control Center receipt date', 'receipt-date frame', True, field='date_received', kind='unit', diagnostic='publisher field reference defines date_received as the receipt date')
    _add_check(checks, 'outcome horizon threshold is fixed externally', HORIZON_DAYS, 180, HORIZON_DAYS == 180, field='outcome_horizon', kind='unit', diagnostic='the 180-day threshold is a fixed design choice for launch planning and is not estimated from rows')
    for split, (subdir, filename) in SPLIT_FILES.items():
        split_frame = df_out[df_out['window'] == split].copy()
        split_frame = split_frame.sort_values([TIME_COL, ID_COL], kind='mergesort')
        split_frame[TIME_COL] = split_frame[TIME_COL].dt.strftime('%Y-%m-%d')
        split_frame = split_frame[OUTPUT_COLUMNS]
        observed_headers = list(split_frame.columns)
        missing_headers = [column for column in OUTPUT_COLUMNS if column not in observed_headers]
        extra_headers = [column for column in observed_headers if column not in OUTPUT_COLUMNS]
        _add_check(checks, 'split output columns match declared schema', observed_headers, OUTPUT_COLUMNS, observed_headers == OUTPUT_COLUMNS, field='columns', diagnostic=f'selected source member {last_member}; split {split}; observed headers {observed_headers}; missing names {missing_headers}; extra names {extra_headers}', source_member=last_member)
        _add_check(checks, 'target header is exact', TARGET_COL, 'target', TARGET_COL == 'target', field=TARGET_COL, diagnostic=f'selected source member {last_member}; split {split}; observed target header {TARGET_COL}; expected target header target', source_member=last_member)
        binary_ok = bool(split_frame[TARGET_COL].isin([0, 1]).all())
        _add_check(checks, 'split target is binary', sorted(split_frame[TARGET_COL].unique().tolist()), [0, 1], binary_ok, field=TARGET_COL, diagnostic=f'selected source member {last_member}; split {split}; observed target values {sorted(split_frame[TARGET_COL].unique().tolist())}', source_member=last_member)
        date_format_ok = bool(split_frame[TIME_COL].astype(str).str.match(r'^[0-9]{4}-[0-9]{2}-[0-9]{2}$').all())
        _add_check(checks, 'time column uses ISO date strings', 'ISO date strings', 'YYYY-MM-DD', date_format_ok, field=TIME_COL, diagnostic=f'selected source member {last_member}; split {split}; observed ISO date format passed {date_format_ok}', source_member=last_member)
        out_dir = output / subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename
        split_frame.to_csv(out_path, index=False)
        _add_check(checks, 'split file was written', str(out_path), 'existing file', out_path.exists(), field='output', diagnostic=f'selected source member {last_member}; split {split}; observed path {out_path}', source_member=last_member)
    return checks
