"""Customer and policy database (fake data, SQLite).

Three tables, modelled on a real BOP Declarations page:
  customers      - who the business is (includes a sensitive tax_id that must never reach the AI)
  policies       - policy number, dates, premium, payments, limits, deductibles, form edition
  policy_forms   - which endorsements ("sticky notes") are attached to each policy

    python src/db.py            # (re)create data/customers.db with 10 fake restaurants
    python src/db.py BOP-DEMO-0001   # show the safe facts for one policy
"""

import hashlib
import hmac
import json
import secrets
import sqlite3
from datetime import datetime
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_DIR / "data" / "customers.db"

SCHEMA = """
CREATE TABLE customers (
    customer_id     TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    business_type   TEXT NOT NULL,
    serves_alcohol  INTEGER NOT NULL,
    address         TEXT,
    email           TEXT,
    tax_id          TEXT              -- sensitive: never sent to the AI
);
CREATE TABLE policies (
    policy_number            TEXT PRIMARY KEY,
    customer_id              TEXT REFERENCES customers(customer_id),
    form_number              TEXT NOT NULL,   -- rulebook, e.g. BP 00 03
    edition                  TEXT NOT NULL,   -- 09 25 or 07 13
    effective_date           TEXT NOT NULL,
    expiration_date          TEXT NOT NULL,
    annual_premium           REAL NOT NULL,
    payment_plan             TEXT NOT NULL,
    next_payment_due         TEXT,
    next_payment_amount      REAL,
    building_limit           INTEGER,
    business_property_limit  INTEGER NOT NULL,
    property_deductible      INTEGER NOT NULL,
    each_occurrence_limit    INTEGER NOT NULL,
    aggregate_limit          INTEGER NOT NULL,
    spoilage_limit           INTEGER,         -- only if BP 07 78 is attached
    customers_autos_limit    INTEGER,         -- only if BP 07 79 is attached
    card_last4               TEXT             -- sensitive: never sent to the AI
);
CREATE TABLE policy_forms (
    policy_number  TEXT REFERENCES policies(policy_number),
    form_number    TEXT NOT NULL,
    title          TEXT NOT NULL
);
CREATE TABLE portal_users (                -- customer web login
    email          TEXT PRIMARY KEY,
    policy_number  TEXT REFERENCES policies(policy_number),
    salt           TEXT NOT NULL,
    password_hash  TEXT NOT NULL           -- PBKDF2-SHA256, never the password itself
);
CREATE TABLE handoff_tickets (             -- questions sent to a licensed agent
    ticket_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at     TEXT NOT NULL,
    policy_number  TEXT NOT NULL,
    customer       TEXT,
    question       TEXT NOT NULL,
    reason         TEXT,
    status         TEXT NOT NULL DEFAULT 'open'
);
"""

DEMO_PASSWORD = "demo1234"
# Every seeded customer can log in with DEMO_PASSWORD; new users sign up and get a sample policy.
DEMO_ACCOUNTS = {f"BOP-DEMO-{i:04d}" for i in range(1, 11)}
MIN_PASSWORD = 8


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000)
    return salt, digest.hex()

R78 = ("BP 07 78", "Restaurants")
R79 = ("BP 07 79", "Restaurants - Loss Or Damage To Customers' Autos")

# customer_id, name, business_type, serves_alcohol, address, email, tax_id,
# policy_number, edition, effective, expiration, premium, plan, next_due, next_amount,
# building, bpp, deductible, occurrence, aggregate, spoilage, autos, card_last4, forms
CUSTOMERS = [
    ("C001", "Bella Cucina Trattoria", "Full-service restaurant that serves beer, wine and cocktails", 1,
     "412 Market St, Springfield, MO", "owner@bellacucina.example", "43-1234567",
     "BOP-DEMO-0001", "09 25", "2026-03-01", "2027-03-01", 6840.0, "Monthly", "2027-01-01", 570.0,
     None, 250000, 1000, 1000000, 2000000, 10000, 50000, "4412", [R78, R79]),
    ("C002", "Sunrise Corner Cafe", "Breakfast and lunch cafe; does not serve alcohol", 0,
     "88 Elm Ave, Columbia, MO", "hello@sunrisecafe.example", "43-2345678",
     "BOP-DEMO-0002", "09 25", "2026-06-15", "2027-06-15", 2950.0, "Annual", None, None,
     None, 90000, 500, 1000000, 2000000, 10000, None, "1188", [R78]),
    ("C003", "Smokestack BBQ & Brew", "Barbecue restaurant with a full bar", 1,
     "1500 Grand Blvd, Kansas City, MO", "pit@smokestack.example", "43-3456789",
     "BOP-DEMO-0003", "07 13", "2026-02-01", "2027-02-01", 9120.0, "Quarterly", "2027-02-01", 2280.0,
     450000, 300000, 2500, 1000000, 2000000, 25000, 75000, "9031", [R78, R79]),
    ("C004", "Pho Saigon", "Vietnamese restaurant that serves beer and wine", 1,
     "22 Olive St, St. Louis, MO", "info@phosaigon.example", "43-4567890",
     "BOP-DEMO-0004", "09 25", "2026-09-01", "2027-09-01", 4310.0, "Monthly", "2027-01-01", 359.17,
     None, 150000, 1000, 1000000, 2000000, 10000, None, "5520", [R78]),
    ("C005", "Green Bowl Salads", "Fast-casual salad shop; does not serve alcohol", 0,
     "9 University Dr, Rolla, MO", "team@greenbowl.example", "43-5678901",
     "BOP-DEMO-0005", "09 25", "2026-01-10", "2027-01-10", 1980.0, "Annual", None, None,
     None, 60000, 500, 1000000, 2000000, None, None, "7714", []),
    ("C006", "The Copper Kettle", "Pub and restaurant with a full bar", 1,
     "301 Main St, Joplin, MO", "pub@copperkettle.example", "43-6789012",
     "BOP-DEMO-0006", "07 13", "2026-03-20", "2027-03-20", 7450.0, "Monthly", "2026-12-20", 620.83,
     380000, 200000, 1000, 1000000, 2000000, 15000, 60000, "3307", [R78, R79]),
    ("C007", "Nonna's Pizzeria", "Family pizzeria that serves beer and wine", 1,
     "77 Cherry St, Springfield, MO", "orders@nonnas.example", "43-7890123",
     "BOP-DEMO-0007", "09 25", "2026-04-01", "2027-04-01", 3670.0, "Semi-annual", None, None,
     None, 120000, 1000, 1000000, 2000000, 10000, None, "6650", [R78]),
    ("C008", "Taqueria El Sol", "Taqueria; does not serve alcohol", 0,
     "450 Broadway, Cape Girardeau, MO", "elsol@taqueria.example", "43-8901234",
     "BOP-DEMO-0008", "09 25", "2026-07-01", "2027-07-01", 2410.0, "Monthly", "2027-01-01", 200.83,
     None, 80000, 500, 1000000, 2000000, 10000, None, "2291", [R78]),
    ("C009", "Harbor Grill", "Seafood restaurant with valet parking and a full bar", 1,
     "1 Riverfront Rd, Hannibal, MO", "dine@harborgrill.example", "43-9012345",
     "BOP-DEMO-0009", "09 25", "2026-05-15", "2027-05-15", 11200.0, "Quarterly", "2027-02-15", 2800.0,
     600000, 350000, 2500, 1000000, 2000000, 30000, 100000, "8843", [R78, R79]),
    ("C010", "Daily Grind Coffee", "Coffee shop; does not serve alcohol", 0,
     "60 College Ave, Warrensburg, MO", "brew@dailygrind.example", "43-0123456",
     "BOP-DEMO-0010", "07 13", "2026-01-05", "2027-01-05", 1650.0, "Annual", None, None,
     None, 45000, 500, 1000000, 2000000, None, None, "0472", []),
]


def create():
    DB_PATH.parent.mkdir(exist_ok=True)
    DB_PATH.unlink(missing_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    for c in CUSTOMERS:
        (cid, name, btype, alcohol, addr, email, tax, pol, ed, eff, exp, prem, plan, due, amt,
         bldg, bpp, ded, occ, agg, spoil, autos, card, forms) = c
        con.execute("INSERT INTO customers VALUES (?,?,?,?,?,?,?)",
                    (cid, name, btype, alcohol, addr, email, tax))
        con.execute("INSERT INTO policies VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (pol, cid, "BP 00 03", ed, eff, exp, prem, plan, due, amt,
                     bldg, bpp, ded, occ, agg, spoil, autos, card))
        for form, title in forms:
            con.execute("INSERT INTO policy_forms VALUES (?,?,?)", (pol, form, title))
        if pol in DEMO_ACCOUNTS:
            salt, pw_hash = hash_password(DEMO_PASSWORD)
            con.execute("INSERT INTO portal_users VALUES (?,?,?,?)", (email, pol, salt, pw_hash))
    con.commit()
    con.close()
    print(f"Created {DB_PATH} with {len(CUSTOMERS)} customers")


# Only these fields may ever be shown to the AI. Everything else (tax_id, card_last4, email)
# stays in the database. This is an allow-list: new columns are hidden unless added here.
SAFE_FIELDS = [
    "policy_number", "name", "business_type", "serves_alcohol", "address",
    "form_number", "edition", "effective_date", "expiration_date",
    "annual_premium", "payment_plan", "next_payment_due", "next_payment_amount",
    "building_limit", "business_property_limit", "property_deductible",
    "each_occurrence_limit", "aggregate_limit", "spoilage_limit", "customers_autos_limit",
]


def get_policy_facts(policy_number):
    """Read-only, fixed query for ONE policy. Returns only the allow-listed fields."""
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)    # read-only connection
    con.row_factory = sqlite3.Row
    row = con.execute("""SELECT * FROM policies p JOIN customers c USING (customer_id)
                         WHERE p.policy_number = ?""", (policy_number,)).fetchone()
    if row is None:
        con.close()
        return None
    forms = con.execute("SELECT form_number, title FROM policy_forms WHERE policy_number = ?",
                        (policy_number,)).fetchall()
    con.close()
    facts = {k: row[k] for k in SAFE_FIELDS}
    facts["serves_alcohol"] = bool(facts["serves_alcohol"])
    facts["endorsements"] = [{"form_number": f["form_number"], "title": f["title"]} for f in forms]
    return facts


def list_policies():
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    rows = con.execute("""SELECT p.policy_number, c.name FROM policies p
                          JOIN customers c USING (customer_id) ORDER BY p.policy_number""").fetchall()
    con.close()
    return rows


def profile_from_facts(facts):
    """The customer profile the RAG uses for filters and prompts."""
    return {
        "customer_name": facts["name"],
        "business_type": facts["business_type"],
        "policy_number": facts["policy_number"],
        "coverage_form": {"form_number": facts["form_number"], "edition": facts["edition"]},
        "endorsements": [e["form_number"] for e in facts["endorsements"]],
    }


def verify_login(email, password):
    """Return the policy number if the email and password match, else None."""
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    row = con.execute("SELECT policy_number, salt, password_hash FROM portal_users WHERE email = ?",
                      ((email or "").strip().lower(),)).fetchone()
    con.close()
    if row is None:
        hash_password(password)                 # same work either way: no timing hint
        return None
    _, attempt = hash_password(password, row[1])
    return row[0] if hmac.compare_digest(attempt, row[2]) else None


def create_demo_customer(business_name, serves_alcohol, valet_parking, email, password):
    """Demo sign-up: anyone can create an account, and we make up a realistic sample policy.
    (A real insurer would instead verify that the person already owns a policy.)
    Returns (policy_number, None) on success or (None, error message)."""
    import random
    from datetime import date, timedelta

    name = " ".join((business_name or "").split())
    email = (email or "").strip().lower()
    if not 2 <= len(name) <= 80:
        return None, "Enter your restaurant's name (2 to 80 characters)."
    if "@" not in email or "." not in email.split("@")[-1]:
        return None, "Enter a valid email."
    if len(password or "") < MIN_PASSWORD:
        return None, f"Choose a password with at least {MIN_PASSWORD} characters."

    con = sqlite3.connect(DB_PATH)
    try:
        if con.execute("SELECT 1 FROM portal_users WHERE email = ?", (email,)).fetchone():
            return None, "That email already has an account. Log in instead."
        n = con.execute("SELECT COUNT(*) FROM customers").fetchone()[0] + 1
        cid, pol = f"C{n:03d}", f"BOP-DEMO-{n:04d}"
        rng = random.Random()
        today = date.today()
        nxt = (today.replace(day=1) + timedelta(days=32)).replace(day=1)
        premium = rng.randrange(2400, 9600, 10)
        btype = ("Restaurant that serves alcohol" if serves_alcohol
                 else "Restaurant; does not serve alcohol")
        if valet_parking:
            btype += ", with valet parking"
        con.execute("INSERT INTO customers VALUES (?,?,?,?,?,?,?)",
                    (cid, name, btype, int(bool(serves_alcohol)), "Demo address", email,
                     f"99-{rng.randrange(10**6, 10**7)}"))
        con.execute("INSERT INTO policies VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (pol, cid, "BP 00 03", "09 25", today.isoformat(),
                     today.replace(year=today.year + 1).isoformat(), float(premium), "Monthly",
                     nxt.isoformat(), round(premium / 12, 2), None,
                     rng.choice([100000, 150000, 200000, 250000]), rng.choice([500, 1000, 2500]),
                     1000000, 2000000, 10000, 50000 if valet_parking else None,
                     f"{rng.randrange(10000):04d}"))
        con.execute("INSERT INTO policy_forms VALUES (?,?,?)", (pol,) + R78)
        if valet_parking:
            con.execute("INSERT INTO policy_forms VALUES (?,?,?)", (pol,) + R79)
        salt, pw_hash = hash_password(password)
        con.execute("INSERT INTO portal_users VALUES (?,?,?,?)", (email, pol, salt, pw_hash))
        con.commit()
        return pol, None
    finally:
        con.close()


def save_ticket(ticket):
    con = sqlite3.connect(DB_PATH)
    cur = con.execute(
        "INSERT INTO handoff_tickets (created_at, policy_number, customer, question, reason) "
        "VALUES (?,?,?,?,?)",
        (datetime.now().isoformat(timespec="seconds"), ticket["policy_number"],
         ticket.get("customer"), ticket["question"], ticket.get("reason")))
    con.commit()
    ticket_id = cur.lastrowid
    con.close()
    return ticket_id


def list_tickets(status=None):
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    sql = "SELECT * FROM handoff_tickets"
    rows = con.execute(sql + (" WHERE status = ?" if status else "") + " ORDER BY ticket_id DESC",
                       (status,) if status else ()).fetchall()
    con.close()
    return [dict(r) for r in rows]


def set_ticket_status(ticket_id, status):
    con = sqlite3.connect(DB_PATH)
    con.execute("UPDATE handoff_tickets SET status = ? WHERE ticket_id = ?", (status, ticket_id))
    con.commit()
    con.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(get_policy_facts(sys.argv[1]), indent=2))
    else:
        create()
