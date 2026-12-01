"""Stage 3 orchestration. Coefficients and cutoffs freeze before their next roles open."""
import argparse
from collections import Counter
from pathlib import Path

from scripts.rescue_timing_20261201.controller_inputs import (
    Archive, CONTROLLER, STUDY, DELAYS, SEVEN, data, freeze, prepare_public, read, training_ids,
)
from scripts.rescue_timing_20261201.controller_model import LOGISTIC, PRICE, RIDGE, POLICIES, fit_bank

CONFIG=STUDY/"STAGE3_CONFIG.json"


def require_protocol():
    config=read(CONFIG)
    assert (config["features"],config["utility_expert_price"],config["ridge_penalty_on_mean_squared_loss"],
            config["logistic_C"])==(list(SEVEN),PRICE,RIDGE,LOGISTIC)
    assert config["rotation_order"]==[
        {"training_band":j,"calibration_band":(j+1)%3,"assessment_band":(j+2)%3} for j in range(3)]
    assert set(config["candidates"])==set(POLICIES) and config["new_branch_arms"]==list(DELAYS)
    assert config["marginal_ranks"]==[1]*3 and config["conditional_ranks"]==[0]*3
    assert config["reserved_ids_allocated"]==0
    check=read(STUDY/"newledger"/"VERIFIED.json")
    assert check["complete"] and check["tasks"]==180 and check["scheduled_paths"]==540
    assert (STUDY/"STAGE3_PROTOCOL.md").is_file()
    return config


def fit():
    destination=CONTROLLER/"FITTED.json"
    if destination.exists():
        raise SystemExit("Three model banks are already frozen.")
    trained=training_ids()
    source=data()
    assert len(source)==736 and Counter(t["band"] for t in source if t["id"] in trained)=={0:60,1:60,2:60}
    models={}
    for j in range(3):
        allowed=[t for t in source if t["band"]==j and t["id"] in trained]
        model,counts=fit_bank(allowed)
        models[str(j)]=dict(training_ids=[r["id"] for r in allowed],model=model,training_proposals=counts)
    freeze(destination,dict(
        status="all models frozen before Stage 3 calibration outcome opening",banks=models,
        feature_order=SEVEN,policies=POLICIES,weight_expert=PRICE,penalty_ridge=RIDGE,logistic_C=LOGISTIC,
    ))
    for j,m in models.items():
        print(j,m["training_proposals"])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","fit","calibrate","assess","replay"))
    cli.add_argument("--packet",type=Path,help="Directory of a portable numerical replay packet.")
    args=cli.parse_args()
    if args.action=="replay":
        from scripts.rescue_timing_20261201.controller_packet import verify_packet
        if args.packet is None:
            verify_packet()
        else:
            verify_packet(args.packet)
        return
    config=require_protocol()
    if args.action=="prepare":
        prepare_public()
    elif args.action=="fit":
        fit()
    elif args.action=="calibrate":
        from scripts.rescue_timing_20261201.controller_analysis import calibrate
        calibrate(config)
    else:
        from scripts.rescue_timing_20261201.controller_analysis import assess
        assess(config)


if __name__=="__main__":
    main()
