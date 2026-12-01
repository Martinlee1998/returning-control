"""Atomic peak-price reservations in integer nanodollars, including every ambiguous call."""
import json

class ProviderBudget:
    def __init__(self,db,cap_dollars):
        self.db=db
        self.limit=round(cap_dollars*10**9)
        db.execute("CREATE TABLE IF NOT EXISTS provider_charges (physical_id INTEGER PRIMARY KEY, reserved INTEGER NOT NULL, known INTEGER)")
        db.execute("CREATE TABLE IF NOT EXISTS provider_balance (singleton INTEGER PRIMARY KEY CHECK (singleton=1), charged INTEGER NOT NULL)")
        db.execute("INSERT OR IGNORE INTO provider_balance VALUES(1,0)")
        db.execute("""CREATE TRIGGER IF NOT EXISTS reserve_charge AFTER INSERT ON provider_charges
            BEGIN UPDATE provider_balance SET charged=charged+coalesce(NEW.known,NEW.reserved) WHERE singleton=1; END""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS settle_charge AFTER UPDATE OF known ON provider_charges
            BEGIN UPDATE provider_balance SET charged=charged+coalesce(NEW.known,NEW.reserved)
                 -coalesce(OLD.known,OLD.reserved) WHERE singleton=1; END""")
        db.commit()
        missing=db.execute("""SELECT COUNT(*) FROM calls c LEFT JOIN provider_charges p ON p.physical_id=c.id
            WHERE c.role='expert' AND p.physical_id IS NULL""").fetchone()[0]
        if missing:
            raise ValueError("budgeted ledger started with unreserved paid request rows")

    def reserve(self,ident,messages,output_cap):
        # Called in the same transaction as the unique physical request INSERT.
        size=len(json.dumps(messages).encode())
        maximum=0 if size>12000 else 300*(size+128)+1200*output_cap
        charged=self.db.execute("SELECT charged FROM provider_balance WHERE singleton=1").fetchone()[0]
        if charged+maximum>self.limit:
            self.db.rollback()
            raise RuntimeError("formal paid budget reservation unavailable; no provider request dispatched")
        self.db.execute("INSERT INTO provider_charges(physical_id,reserved) VALUES(?,?)",(ident,maximum))

    def settle(self,ident,receipt):
        usage=receipt.get("usage") or {}
        if "prompt_tokens" in usage and "completion_tokens" in usage:
            cost=300*int(usage["prompt_tokens"])+1200*int(usage["completion_tokens"])
            self.db.execute("UPDATE provider_charges SET known=? WHERE physical_id=?",(cost,ident))
        elif receipt["status"]=="input_limit":
            self.db.execute("UPDATE provider_charges SET known=0 WHERE physical_id=?",(ident,))
