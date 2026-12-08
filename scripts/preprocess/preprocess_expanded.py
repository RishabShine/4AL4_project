# 41 features: do more team statistics improve next season predictions?
# added six statistics from each of the three previous seasons to the original 23

from preprocess import HISTORICAL_STATS, save_feature_dataset


EXPANDED_STATS = {
    **HISTORICAL_STATS,
    "srs": "srs",
    "pace": "pace",
    "x3p_ar": "three_point_attempt_rate",
    "ft_fga": "ft_per_fga",
    "opp_e_fg_percent": "opp_efg_pct",
    "opp_tov_percent": "opp_tov_pct",
}


def main():
    save_feature_dataset("expanded", EXPANDED_STATS)


if __name__ == "__main__":
    main()
