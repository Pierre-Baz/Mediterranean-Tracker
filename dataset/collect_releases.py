"""Import selected dishes from the public MENA-150 and FFoCat image archives."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
from pathlib import Path
import re
import struct
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile
import zlib

from dataset_files import CACHE, ROOT, read_table, release_label, save_image, write_json


RELEASES = {
    "mena150": {
        "record": "https://zenodo.org/records/10787088",
        "archive": "MENA-150.zip",
        "bytes": 3554879241,
        "creator": "Nauman Ullah Gilal, Marwa Qaraqe, Jens Schneider and Agus Marco",
        "splits": {"training_exif": "train", "testing_exif": "test"},
    },
    "ffocat": {
        "record": "https://zenodo.org/records/5840047",
        "archive": "FFoCat.zip",
        "bytes": 14860864043,
        "creator": "Ivan Donadello and Mauro Dragoni",
        "splits": {"train": "train", "valid": "validation", "test": "test"},
    },
}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
USER_AGENT = "MediterraneanTrackerCourseDataset/1.0 (USJ ESIB food recognition coursework)"
ZIP_HEADER = struct.Struct("<4s5H3L2H")


class RemoteArchive:
    """Read byte ranges from a public ZIP, optionally reusing a local download prefix."""

    def __init__(self, release, local_prefix=None):
        self.url = f"{release['record']}/files/{release['archive']}?download=1"
        self.size = release["bytes"]
        self.local_prefix = local_prefix

    def read_range(self, start, end):
        if self.local_prefix and self.local_prefix.is_file() and self.local_prefix.stat().st_size >= end:
            with self.local_prefix.open("rb") as file:
                file.seek(start)
                return file.read(end - start)

        request = Request(
            self.url, headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": USER_AGENT}
        )
        for attempt in range(4):
            try:
                with urlopen(request, timeout=30) as response:
                    content_range = response.headers.get("Content-Range", "")
                    expected = f"bytes {start}-{end - 1}/{self.size}"
                    if response.status != 206 or content_range != expected:
                        raise ValueError(f"Expected {expected}, received {response.status} {content_range}")
                    data = response.read(end - start + 1)
                    if len(data) != end - start:
                        raise OSError("Truncated archive range")
                    return data
            except (URLError, TimeoutError, OSError, IncompleteRead) as error:
                if attempt == 3 or isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}:
                    raise
                retry_after = error.headers.get("Retry-After", "") if isinstance(error, HTTPError) else ""
                time.sleep(min(int(retry_after), 60) if retry_after.isdecimal() else 2 ** attempt)

    def index(self):
        length = min(self.size, 8 * 1024 * 1024)
        start = self.size - length
        tail = ArchiveTail(self, start, self.read_range(start, self.size))
        with zipfile.ZipFile(tail) as archive:
            members = archive.infolist()
            return sorted(members, key=lambda member: member.header_offset), archive.start_dir


class ArchiveTail:
    """Expose the downloaded ZIP directory at its original file offsets."""

    def __init__(self, source, start, data):
        self.source = source
        self.start = start
        self.data = data
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.source.size)[whence] + offset
        return self.position

    def read(self, size=-1):
        available = max(self.source.size - self.position, 0)
        size = available if size < 0 else min(size, available)
        if not size:
            return b""
        if self.position < self.start:
            data = self.source.read_range(self.position, self.position + size)
        else:
            offset = self.position - self.start
            data = self.data[offset:offset + size]
        self.position += len(data)
        return data


def member_bytes(block, start, member):
    offset = member.header_offset - start
    signature, _, flags, method, *fields = ZIP_HEADER.unpack_from(block, offset)
    name_length, extra_length = fields[-2:]
    if signature != b"PK\x03\x04" or flags & 1:
        raise ValueError(f"Unsupported ZIP entry {member.filename}")
    data_start = offset + ZIP_HEADER.size + name_length + extra_length
    compressed = block[data_start : data_start + member.compress_size]
    if method == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(compressed, -15)
    elif method == zipfile.ZIP_STORED:
        data = compressed
    else:
        raise ValueError(f"Unsupported ZIP compression {method}")
    if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
        raise ValueError(f"ZIP checksum failed for {member.filename}")
    return data


def select_members(source, collection, release, mapping):
    groups = defaultdict(list)
    members, directory_start = source.index()
    ends = [member.header_offset for member in members[1:]] + [directory_start]
    for member, end in zip(members, ends):
        if not member.filename.lower().endswith(IMAGE_EXTENSIONS):
            continue
        parts = member.filename.split("/")
        if len(parts) < 3 or "__MACOSX" in parts:
            continue
        split, label = parts[-3:-1]
        if split not in release["splits"]:
            continue
        upstream_label = release_label(collection, label)
        if upstream_label not in mapping:
            continue
        groups[(split, upstream_label)].append((member, end))
    return groups


def cache_target(collection, dish_id, member):
    member_id = hashlib.sha256(member.filename.encode()).hexdigest()[:20]
    image_id = f"{collection}_{member_id}"
    record = CACHE / "records" / collection / dish_id / f"{image_id}.json"
    return image_id, record


def import_group(source, collection, release, mapping, key, candidates, limit, offset):
    split, upstream_label = key
    dish_id = mapping[upstream_label]
    selected = candidates[offset:] if limit == 0 else candidates[offset : offset + limit]
    missing = []
    for member, end in selected:
        image_id, record = cache_target(collection, dish_id, member)
        relative_path = f"images/{collection}/{dish_id}/{image_id}.jpg"
        if not record.is_file() or not (ROOT / relative_path).is_file():
            missing.append((member, end, image_id, record, relative_path))

    imported = len(selected) - len(missing)
    start_index = 0
    while start_index < len(missing):
        start = missing[start_index][0].header_offset
        end_index = start_index + 1
        while end_index < len(missing) and missing[end_index][1] - start <= 12 * 1024 * 1024:
            end_index += 1
        batch = missing[start_index:end_index]
        block = source.read_range(start, batch[-1][1])
        for member, _, image_id, record, relative_path in batch:
            try:
                raw = member_bytes(block, start, member)
                photo = save_image(raw, relative_path)
            except (OSError, ValueError, SyntaxError, zlib.error) as error:
                print(f"image_error\t{member.filename}\t{error}", flush=True)
                continue
            upstream_split = release["splits"][split]
            record_data = {
                "image_id": image_id,
                "dish_id": dish_id,
                "variant": "",
                "collection": collection,
                "source_title": member.filename,
                "source_url": release["record"],
                "image_url": "",
                "creator": release["creator"],
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "license_scope": "dataset_release",
                "source_group": f"{collection}:{upstream_split}",
                "label_evidence": (
                    "mena150_publisher_reviewed" if collection == "mena150" and upstream_split == "test"
                    else f"{collection}_publisher_label"
                ),
                "upstream_split": upstream_split,
                "original_hash": hashlib.sha256(raw).hexdigest(),
            }
            write_json(record, record_data | photo)
            imported += 1
        start_index = end_index
    print(f"{collection}\t{dish_id}\t{split}\t{imported}/{len(selected)}\t{len(candidates)} available", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", choices=RELEASES)
    parser.add_argument("--train", type=int, default=100, help="Train images per dish, or 0 for all")
    parser.add_argument("--holdout", type=int, default=50, help="Images per dish and source holdout split")
    parser.add_argument("--offset", type=int, default=0, help="First image to import within each source split")
    parser.add_argument("--dish", action="append", help="Import only this dish ID. May be repeated.")
    parser.add_argument("--local-prefix", type=Path, help="Optional complete or partially downloaded ZIP")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if min(args.train, args.holdout, args.offset) < 0 or args.workers < 1:
        parser.error("Counts must be non-negative and workers must be positive")
    release = RELEASES[args.collection]
    source = RemoteArchive(release, args.local_prefix)
    mapping = {
        row["upstream_label"]: row["dish_id"]
        for row in read_table(ROOT / "release_labels.tsv")
        if row["collection"] == args.collection
    }
    if args.dish:
        unknown = set(args.dish) - set(mapping.values())
        if unknown:
            parser.error(f"Unknown dish IDs for {args.collection}: {', '.join(sorted(unknown))}")
        mapping = {label: dish_id for label, dish_id in mapping.items() if dish_id in args.dish}
    groups = select_members(source, args.collection, release, mapping)
    found = {label for _, label in groups}
    if missing := mapping.keys() - found:
        print(f"Missing source labels: {', '.join(sorted(missing))}", flush=True)
    print(f"{args.collection}: {len(found)} matched source classes, {len(groups)} groups", flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            key: pool.submit(
                import_group, source, args.collection, release, mapping, key, candidates,
                args.train if release["splits"][key[0]] == "train" else args.holdout, args.offset,
            )
            for key, candidates in groups.items()
        }
        for key, future in futures.items():
            try:
                future.result()
            except (OSError, ValueError, IncompleteRead) as error:
                failures.append(key)
                print(f"group_error\t{key}\t{error}", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} groups need a retry")


if __name__ == "__main__":
    main()
