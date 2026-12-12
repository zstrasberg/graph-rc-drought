from __future__ import annotations

from pathlib import Path
import sys

repo_root = Path.cwd()
sys.path.append(str(repo_root))

from src.paths import DATA_ROOT
from src.preprocessing.concat_teleconnections import (
    TeleconnectionConcatenator,
    TeleconnectionConfig,
)


PROJECT_ROOT = DATA_ROOT

REGIONS = (
    "san_joaquin",
    "rio_grande_elephant_butte",
    "smoky_hill",
    "puget_sound",
    "white_yampa",
)

# Each teleconnection can use its own lag list.
# A 0-week variable is added automatically for every teleconnection,
# even when 0 is not explicitly listed below.
TELECONNECTIONS = (
    TeleconnectionConfig(
        name="NINO34",
        path="teleconnections/nina34.anom.csv",
        file_format="date_value",
        lag_weeks=(13,),
        units="degrees C anomaly",
    ),
    TeleconnectionConfig(
        name="AMO",
        path="teleconnections/csu_amo.csv",
        file_format="year_month_csv",
        lag_weeks=(26,),
        units="standardized index value",
    ),
    TeleconnectionConfig(
        name="PDO",
        path="teleconnections/ersst_pdo.txt",
        file_format="year_month_whitespace",
        lag_weeks=(26,),
        units="index value",
        missing_values=(-9999.0, -99.99, 99.99),
    ),
)


def main() -> None:
    concatenator = TeleconnectionConcatenator(
        project_root=PROJECT_ROOT,
        regions=REGIONS,
        filename_template=(
            "regions/{region}/processed/"
            "{region}_weekly_19791007_20241006_8km.nc"
        ),
        mask_var="PREC_ACC_NC",
    )

    concatenator.run(
        configs=TELECONNECTIONS,
        regions=REGIONS,
    )


if __name__ == "__main__":
    main()