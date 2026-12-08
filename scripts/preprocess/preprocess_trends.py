# 50 features: do averages, trends, and consistency help beyond the expanded stats?
# add three season mean, slope, and standard deviation for win%, net rating, and SRS.

from preprocess import save_feature_dataset
from preprocess_expanded import EXPANDED_STATS


def main():
    save_feature_dataset("trends", EXPANDED_STATS, include_summaries=True)


if __name__ == "__main__":
    main()
