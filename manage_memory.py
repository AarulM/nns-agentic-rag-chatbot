"""
Inspect and repair the assistant's long-term memory.

Long-term facts (memory_store.UserFactStore) have no expiry by design —
"the user's badge number is 40213" should survive. The flip side is that a
WRONG fact is equally permanent, and it is injected into every later
conversation: a single test message ("...and that i quit") became the
stored fact "The user has quit their job", after which the assistant
refused routine requests because it believed the user had resigned.

Extraction is now guarded against that class of fact, but anything already
written before the guard existed is still in the table. This script is how
you see it and get rid of it.

    python manage_memory.py list                 # show stored facts
    python manage_memory.py forget "quit"        # delete facts matching text
    python manage_memory.py forget-all           # delete every fact

Deletes are backed up to memory_backup_<actor>_<timestamp>.json in the
working directory first, so a mistake here is recoverable.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import boto3
from boto3.dynamodb.conditions import Key

sys.path.insert(0, str(Path(__file__).resolve().parent / "agents"))

from aws_config import REGION, MEMORY_TABLE  # noqa: E402

DEFAULT_ACTOR = "local_test_user"


def _table():
    if not MEMORY_TABLE:
        sys.exit("MEMORY_TABLE is not configured — check .env / Parameter Store.")
    return boto3.resource("dynamodb", region_name=REGION).Table(MEMORY_TABLE)


def _facts(actor: str) -> list[dict]:
    response = _table().query(
        KeyConditionExpression=Key("PK").eq(f"FACT#{actor}"),
        ScanIndexForward=False,
    )
    return response.get("Items", [])


def _sessions(actor: str) -> list[dict]:
    """Short-term conversation turns. These expire on their own (7-day TTL),
    but are worth showing so 'why does it know that?' has a complete answer."""
    response = _table().scan(
        FilterExpression=Key("PK").begins_with(f"SESSION#{actor}#"),
    )
    return response.get("Items", [])


def cmd_list(actor: str, show_sessions: bool) -> None:
    facts = _facts(actor)
    print(f"\nLong-term facts for {actor!r} in {MEMORY_TABLE} ({REGION}):")
    if not facts:
        print("  (none)")
    for item in facts:
        print(f"  - {item['text']}")

    if show_sessions:
        turns = _sessions(actor)
        print(f"\nShort-term turns (expire after 7 days): {len(turns)}")
        for item in sorted(turns, key=lambda i: i["SK"])[-20:]:
            print(f"  [{item.get('role', '?'):9}] {item.get('text', '')[:90]}")
    print()


def _backup(actor: str, items: list[dict]) -> Path:
    path = Path(f"memory_backup_{actor}_{time.strftime('%Y%m%d-%H%M%S')}.json")
    path.write_text(json.dumps(items, indent=2, default=str))
    return path


def _delete(actor: str, items: list[dict]) -> None:
    if not items:
        print("Nothing matched — no changes made.")
        return

    print(f"\nAbout to delete {len(items)} fact(s) for {actor!r}:")
    for item in items:
        print(f"  - {item['text']}")
    if input("\nType 'yes' to confirm: ").strip().lower() != "yes":
        print("Aborted — nothing deleted.")
        return

    backup = _backup(actor, items)
    table = _table()
    for item in items:
        table.delete_item(Key={"PK": item["PK"], "SK": item["SK"]})
    print(f"Deleted {len(items)} fact(s). Backup written to {backup}")


def cmd_forget(actor: str, needle: str) -> None:
    matches = [i for i in _facts(actor) if needle.lower() in i["text"].lower()]
    _delete(actor, matches)


def cmd_forget_all(actor: str) -> None:
    _delete(actor, _facts(actor))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", default=DEFAULT_ACTOR, help="actor id (default: %(default)s)")
    sub = parser.add_subparsers(dest="command", required=True)

    listing = sub.add_parser("list", help="show what the assistant remembers")
    listing.add_argument("--sessions", action="store_true", help="also show recent turns")

    forget = sub.add_parser("forget", help="delete facts containing TEXT")
    forget.add_argument("text")

    sub.add_parser("forget-all", help="delete every stored fact for the actor")

    args = parser.parse_args()
    if args.command == "list":
        cmd_list(args.actor, args.sessions)
    elif args.command == "forget":
        cmd_forget(args.actor, args.text)
    else:
        cmd_forget_all(args.actor)


if __name__ == "__main__":
    main()
