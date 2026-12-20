"""Download real Treasury par yields, preserving raw responses and provenance."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--years', nargs='+', type=int, default=list(range(2020, 2026)))
    args = p.parse_args()
    folder = ROOT / 'data'
    folder.mkdir(exist_ok=True)
    manifest = folder / 'sources.json'
    records = json.loads(manifest.read_text()) if manifest.exists() else []
    for year in args.years:
        target = folder / f'treasury_{year}.csv'
        if target.exists():
            print(f'Cached: {target.name}')
            continue
        url = f'https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv'
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            raw = urllib.request.urlopen(req, timeout=45).read()
            if b'Date' not in raw[:1000] or b'<html' in raw[:1000].lower():
                raise ValueError('Response is not a Treasury CSV')
            target.write_bytes(raw)
            records.append({'file': target.name, 'url': url, 'download_date': dt.datetime.now(dt.timezone.utc).isoformat(), 'sha256': hashlib.sha256(raw).hexdigest(), 'kind': 'real Treasury par yields'})
            manifest.write_text(json.dumps(records, indent=2) + '\n')
            print(f'Downloaded {target.name}: {len(raw)} bytes')
        except Exception as exc:
            with (folder / 'download_failures.log').open('a') as f:
                f.write(f'{dt.datetime.now(dt.timezone.utc).isoformat()} {url} {exc}\n')
            print(f'Failed {year}: {exc}')
    if not list(folder.glob('treasury_*.csv')):
        raise SystemExit('No real downloads available. See failure log.')

if __name__ == '__main__':
    main()
