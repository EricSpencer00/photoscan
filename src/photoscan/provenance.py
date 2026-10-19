"""Photo provenance: checksums, licences, capture dates and Commons attribution.

Ported from EarthCraft's facade_photos.py rules: inputs are checksummed and every
derived output carries author/licence/source so redistribution can honour CC BY(-SA).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import html
import json
import re
from pathlib import Path

import requests

COMMONS_API = 'https://commons.wikimedia.org/w/api.php'
USER_AGENT = 'photoscan/0.1 (local research; https://commons.wikimedia.org/wiki/Commons:API)'
OPEN_LICENCES = re.compile(r'^(CC0|CC BY(-SA)? [0-9.]+|Public domain|PD.*|No restrictions)', re.I)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def strip_html(text: str | None) -> str:
    return html.unescape(re.sub(r'<[^>]+>', '', text or '')).strip()


@dataclass
class PhotoRecord:
    id: str
    file: str                       # path relative to the photo set's directory
    sha256: str
    source_url: str = ''
    author: str = ''
    licence: str = ''
    licence_url: str = ''
    date_from: str | None = None    # ISO date; the interval covers uncertain historical dates
    date_to: str | None = None
    gps: tuple[float, float] | None = None   # claimed camera lat/lon, never trusted without checks
    greyscale: bool = False
    notes: list[str] = field(default_factory=list)

    def attribution(self) -> str:
        return f'"{self.id}" by {self.author or "unknown"}, {self.licence or "licence unknown"}, {self.source_url}'

    def overlaps(self, epoch: tuple[str, str] | None) -> bool:
        if epoch is None:
            return True
        lo, hi = self.date_from or '0000', self.date_to or self.date_from or '9999'
        return not (hi < epoch[0] or lo > epoch[1])


class PhotoSet:
    """A directory of photos plus ``photos.json`` (list of PhotoRecord)."""

    def __init__(self, root):
        self.root = Path(root)
        self.records = [PhotoRecord(**r) for r in json.loads((self.root / 'photos.json').read_text())]

    def verify(self):
        for r in self.records:
            if sha256(self.root / r.file) != r.sha256:
                raise ValueError(f'Photo checksum changed: {r.file}')
        return self

    def path(self, r: PhotoRecord) -> Path:
        return self.root / r.file

    def select(self, epoch=None):
        return [r for r in self.records if r.overlaps(epoch)]

    def attributions(self, records=None):
        return [r.attribution() for r in (records or self.records)]


def _commons(params):
    params = {'format': 'json', 'formatversion': 2, **params}
    r = requests.get(COMMONS_API, params=params, headers={'User-Agent': USER_AGENT}, timeout=60)
    r.raise_for_status()
    return r.json()


def commons_category(category: str, limit=200):
    """File titles in a Commons category (no recursion)."""
    titles, cont = [], {}
    while len(titles) < limit:
        data = _commons({'action': 'query', 'list': 'categorymembers', 'cmtitle': 'Category:' + category,
                         'cmtype': 'file', 'cmlimit': 500, **cont})
        titles += [m['title'] for m in data['query']['categorymembers']]
        if 'continue' not in data:
            break
        cont = data['continue']
    return titles[:limit]


def commons_fetch(titles, dest, width=2048, max_bytes=400 * 2**20, epoch=None):
    """Download open-licence Commons photos (scaled to ``width``) with full attribution.

    Refuses to overwrite an existing set. Files without an open licence are skipped.
    The original's SHA-1 from Commons is recorded; the scaled bytes get their own SHA-256.
    """
    dest = Path(dest)
    if (dest / 'photos.json').exists():
        raise FileExistsError(f'{dest}/photos.json exists; photo sets are frozen')
    dest.mkdir(parents=True, exist_ok=True)
    records, total = [], 0
    for i in range(0, len(titles), 40):
        data = _commons({'action': 'query', 'titles': '|'.join(titles[i:i + 40]), 'prop': 'imageinfo',
                         'iiprop': 'url|sha1|size|mime|extmetadata', 'iiurlwidth': width})
        for page in data['query']['pages']:
            info = (page.get('imageinfo') or [None])[0]
            if not info or info.get('mime') not in ('image/jpeg', 'image/png'):
                continue
            meta = {k: v.get('value') for k, v in info.get('extmetadata', {}).items()}
            licence = strip_html(meta.get('LicenseShortName'))
            if not OPEN_LICENCES.match(licence):
                continue
            date = strip_html(meta.get('DateTimeOriginal'))[:10] or None
            if date and not re.match(r'^\d{4}(-\d{2}(-\d{2})?)?$', date):
                date = (re.search(r'\d{4}', date) or [None])[0]
            lat, lon = meta.get('GPSLatitude'), meta.get('GPSLongitude')
            ident = re.sub(r'[^A-Za-z0-9]+', '-', page['title'][5:].rsplit('.', 1)[0])[:80].strip('-')
            url = info.get('thumburl') or info['url']
            body = requests.get(url, headers={'User-Agent': USER_AGENT}, timeout=120).content
            total += len(body)
            if total > max_bytes:
                raise ValueError('Photo download budget exceeded')
            ext = '.png' if info['mime'] == 'image/png' else '.jpg'
            base, k = ident, 1
            while (dest / (ident + ext)).exists():   # distinct titles can share a slug
                k += 1
                ident = f'{base}-{k}'
            name = ident + ext
            (dest / name).write_bytes(body)
            rec = PhotoRecord(ident, name, hashlib.sha256(body).hexdigest(), info['descriptionurl'],
                              strip_html(meta.get('Artist')), licence, meta.get('LicenseUrl') or '',
                              date, date, (float(lat), float(lon)) if lat and lon else None,
                              notes=[f'commons original sha1 {info["sha1"]}', f'scaled to width {width}'])
            if rec.overlaps(epoch):
                records.append(rec)
            else:
                (dest / name).unlink()
    (dest / 'photos.json').write_text(json.dumps([asdict(r) for r in records], indent=1))
    return records
