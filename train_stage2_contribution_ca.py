"""Train or test E5-no-mask-CA on MRNet using the shared Stage 2 runner."""
from pathlib import Path

from stage2_contribution_ca import IntraViewContributionStage2
from train_stage2_contribution import main


if __name__ == "__main__":
    main(model_type=IntraViewContributionStage2,
         default_config=Path(__file__).with_name("stage2_contribution_e5_no_mask_ca.yaml"),
         variant="E5-no-mask-CA")
