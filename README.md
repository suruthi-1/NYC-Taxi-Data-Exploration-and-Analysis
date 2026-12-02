# NYC Taxi Data Exploration and Analysis

<p align="center">
  <img src="banner.png" width="100%">
</p>

<h1 align="center">🚕 NYC Taxi Data Exploration</h1>

<p align="center">
  An End-to-End Python Data Analytics Project
</p>

An end-to-end data analytics project on **11.2 million NYC Yellow Taxi trips (January-March 2025)**. It cleans and profiles the data, explores fare, tip and demand patterns, tests three hypotheses, builds a baseline fare-prediction model and includes an animated taxi simulation. The whole pipeline is a single Python file that runs in **under two minutes** on a laptop.

## Results at a glance

| | |
|---|---|
| Trips loaded | **11,198,026** (3 monthly Parquet files) |
| Trips after cleaning | **10,286,434** (911,592 removed, 8.14%, every rule logged) |
| Charts | **10** |
| Hypothesis tests | **3**, each with an effect size |
| Fare model (test RMSE) | **$3.50**, versus **$14.95** for a naive average-fare guess (76.6% lower error, R-squared 0.945) |
| Full pipeline run time | **1.8 minutes** (109 seconds, stages 1-7) |

## Project description

A transport analytics start-up wants to understand fare, tip and demand patterns in New York City taxi trips to inform a pricing study. This project uses the public NYC Taxi and Limousine Commission (TLC) trip records to answer those questions with reproducible, documented analysis.

## Objectives

1. Load three consecutive months of Yellow Taxi data (over one million rows) with efficient data types and Parquet.
2. Profile missing values, duplicates, invalid records and outliers.
3. Apply documented cleaning rules and log how many rows each rule removes.
4. Join the Taxi Zone Lookup to analyse trips by borough and zone.
5. Engineer features (hour, weekday, month, duration, speed, fare per mile, tip percentage, airport flag).
6. Explore fare, distance, tip and demand patterns with at least eight charts.
7. Run three hypothesis tests and report effect sizes.
8. Build a baseline fare model and compare it with naive estimates using RMSE and cross-validation.
9. Produce a one-page summary report that states the limitations of the data.

## Technologies used

Python 3.13, pandas, NumPy, Matplotlib, Seaborn, SciPy, scikit-learn, PyArrow, ReportLab. The code was written in Windows Notepad and run from Command Prompt.

## Dataset

NYC Taxi and Limousine Commission (TLC) Trip Record Data: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

| File | Rows |
|---|---|
| `yellow_tripdata_2025-01.parquet` | 3,475,226 |
| `yellow_tripdata_2025-02.parquet` | 3,577,543 |
| `yellow_tripdata_2025-03.parquet` | 4,145,257 |
| `taxi_zone_lookup.csv` | 265 zones |

The data files are large and are **not stored in this repository** (see `.gitignore`). Download them as shown in the installation steps.

## Project structure

    NYC_Taxi_Data_Exploration/
    ├── banner.png                       README banner image
    ├── dataset/                         data files (downloaded, not in the repo)
    ├── output/
    │   ├── chart/                       10 PNG charts
    │   ├── Simulation/                  simulation screenshots (Morning.png, Evening.png)
    │   ├── cleaning_log.csv             rows removed by each cleaning rule
    │   ├── missing_value_profile.csv    missing values per column
    │   ├── hypothesis_test_results.csv  results of the 3 hypothesis tests
    │   ├── model_results.csv            fare model results
    │   ├── runtime_log.csv              run time of each stage
    │   └── summary_report.pdf           one-page summary report
    ├── taxi_simulation.gif              animated simulation
    ├── NYC_Taxi_Analysis_Report.docx    full report
    ├── nyc_taxi_analysis.py             the whole project in one file (8 stages)
    ├── requirements.txt                 Python libraries needed
    └── README.md                        this file


The program also creates large intermediate files in output/ (cleaned and processed Parquet files, a saved model). They are excluded from the repository and are re-created when you run it.

## Installation

1. Install Python 3.13 from https://www.python.org/downloads/windows/ and tick **Add python.exe to PATH**.
2. Open Command Prompt in the project folder and install the libraries:

   ```
   python -m pip install -r requirements.txt
   ```

3. Download the data into the `dataset` folder:

   ```
   curl -L -o dataset\yellow_tripdata_2025-01.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet
   curl -L -o dataset\yellow_tripdata_2025-02.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-02.parquet
   curl -L -o dataset\yellow_tripdata_2025-03.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-03.parquet
   curl -L -o dataset\taxi_zone_lookup.csv https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv
   ```

If a link fails, download the same files from the TLC page above and place them in `dataset`.

## How to run

The whole project is one file with eight stages. Run it from the project folder:

```
python nyc_taxi_analysis.py
```

This runs stages 1-7 and then opens the taxi simulation window. To run only some stages:

```
python nyc_taxi_analysis.py 4 5 6      (charts, tests, model)
python nyc_taxi_analysis.py 8          (simulation only)
python nyc_taxi_analysis.py 8 --save   (save the simulation as a GIF)
```

| Stage | What it does | Run time on the author's laptop |
|---|---|---|
| 1 | Loads and combines the three monthly Parquet files with compact data types | 28.4 s |
| 2 | Applies 12 documented cleaning rules and writes `output/cleaning_log.csv` | 25.1 s |
| 3 | Creates features and joins the taxi zone lookup | 11.6 s |
| 4 | Creates 10 charts with interpretations | 8.4 s |
| 5 | Runs 3 hypothesis tests with effect sizes | 1.7 s |
| 6 | Trains a baseline fare model with cross-validation (RMSE) | 33.8 s |
| 7 | Builds the one-page PDF report | 0.3 s |
| 8 | Animated taxi simulation based on the real data | interactive |

Run times are measured and saved in `output/runtime_log.csv`. Stages 1-7 took about 109 seconds in total, so the 10-minute target was met.

## Data cleaning

Twelve rules are applied in order, and 10 of them removed rows (R01 and R03 found nothing to remove). A row is removed by the **first** rule that catches it, so no row is counted twice. Removed rows are not silently deleted: they are saved, with the rule name, in a separate file. The full log is in `output/cleaning_log.csv`.

| Rule | Type | Rows removed |
|---|---|---|
| R01 Missing required fields | Invalid | 0 |
| R02 Invalid timestamps (missing, or pickup outside Jan-Mar 2025) | Invalid | 25 |
| R03 Duplicate records | Invalid | 0 |
| R04 Zero or negative fare | Invalid | 539,990 |
| R05 Zero or negative distance | Invalid | 244,684 |
| R06 Invalid duration (not positive, or over 24 hours) | Invalid | 27,391 |
| R07 Zero passengers | Invalid | 66,032 |
| R08 Unrealistic speed (over 80 mph) | Invalid | 2,531 |
| R09 Invalid tip (negative, or a tip on a cash trip) | Invalid | 61 |
| R10 Extreme fare (above the 99.9th percentile) | Outlier | 10,308 |
| R11 Extreme distance (above the 99.9th percentile) | Outlier | 10,278 |
| R12 Extreme duration (above the 99.9th percentile) | Outlier | 10,292 |
| **Total** | | **911,592 (8.14%)** |

**Notes:**

- **R04 is the largest removal** (539,990 rows, 4.82% of the data). Together, R04 and R05 remove 7.0% of the original data. The rule treats a zero or negative fare as a void, refund or error.
- 2,263,749 rows (20.2%) have no passenger count in the raw data (1,766,359 remain after cleaning). These are kept, because a missing count is not the same as a count of zero and passenger count is not used in the analysis.
- The "outlier" rules remove extreme but possibly real trips and are labelled separately from the "invalid" rules.
- Unusual trips that are kept are listed in the log as "flagged only": 37,994 very slow trips (under 1 mph) and 10,056 card trips where the tip is larger than the fare.

## Key findings

- **Fares:** the median fare is $13.50 and the mean $18.19, so a small number of long trips pull the average up. 99% of fares are $70.00 or less.
- **Distance drives fare:** fare and distance are very strongly related (correlation 0.94), at about $3.63 per extra mile.
- **Trips are short:** the median trip is 1.76 miles and 12.1 minutes, and 72.5% of trips are 3 miles or less.
- **Demand by time:** demand peaks on Thursday at 6 PM (121,063 trips) and is lowest around 4 AM. Saturday has the most trips overall.
- **Demand by place:** Manhattan accounts for 88.4% of pickups, followed by Queens (8.3%).
- **Airport trips:** they are 8.1% of trips, with an average fare of $54.24 versus $15.02 for other trips (3.6 times higher). Their average distance is 12.9 miles versus 2.3 miles.
- **Payments and tips:** 71.2% of trips are paid by credit card and 10.2% by cash. The median card tip is 27.0% of the metered fare, and 5.8% of card trips have no tip.
- **Highest and lowest fares by hour:** the highest average fare is at 5 AM ($25.43, on trips averaging 5.7 miles) and the lowest at 2 AM ($16.60, on trips averaging 3.1 miles).
## Hypothesis tests

Tip tests use credit-card trips only, because cash tips are not recorded. Each test uses a fixed random sample of 500,000 trips (seed 42) and a significance level of 0.0167 (Bonferroni correction for three tests).

| Hypothesis | Test | p-value | Effect size | Result |
|---|---|---|---|---|
| H1: tip % differs by pickup hour | Kruskal-Wallis | < 0.001 | epsilon-squared 0.014 (small) | In the 500,000-trip sample the mean tip ranges from 22.7% (5 AM) to 27.8% (6 PM). Statistically significant but a small effect. |
| H2: tip % differs between airport and other trips | Mann-Whitney U (Welch t-test as cross-check) | < 0.001 | rank-biserial r = -0.29 (small) | Airport trips tip less (mean 22.0% versus 26.3%), a small effect. |
| H3: mean fare differs between weekdays and weekends | Welch t-test (Mann-Whitney U as robustness check) | 0.702 | Cohen's d = -0.001 (negligible) | No difference in average fare ($18.20 versus $18.18). |

With millions of trips, even tiny differences give very small p-values, so the effect sizes are the more useful number. For H3 the rank-based check does detect a small difference in the overall shape of the fare distribution, even though the average fare is the same.

**How to read the tip results:**

- **Tip percentage is highly skewed** (a few very small fares give extreme percentages), which is why rank-based tests are used for H1 and H2. The median card tip (27.0%) is a more reliable summary than the mean.
- **Airport caveat for H2:** airport trips have flat or very high fares, and tolls are not part of the tip denominator, so the lower airport tip percentage may partly reflect fare structure and not passenger behaviour.

## Machine learning: fare prediction

- **Target:** `fare_amount` (the metered fare). Tips and tolls are excluded from the target.
- **Inputs:** trip distance, trip duration, pickup hour, pickup and drop-off zone, pickup and drop-off borough.
- **No data leakage:** tips, tolls, surcharges and the total amount are not used as inputs.
- **Data:** a random sample of 1,000,000 trips (the sample mean and standard deviation of fare match the full data), split 80% training and 20% test. Five-fold cross-validation is run on the training part.

| Model | CV RMSE | Test RMSE | Test MAE | Test R-squared |
|---|---|---|---|---|
| Naive baseline: always the mean fare | $14.93 | $14.95 | $10.13 | 0.000 |
| Naive baseline: median $/mile x distance | - | $15.41 | $7.50 | -0.063 |
| Linear regression | $4.39 | $4.40 | $1.94 | 0.913 |
| **Gradient boosting (HistGradientBoosting)** | **$3.52** | **$3.50** | **$1.33** | **0.945** |

The best model has a test RMSE of **$3.50 versus $14.95** for the naive mean baseline, which is **76.6% lower error**. The "dollars per mile" rule of thumb is 3.1% worse than the plain average in RMSE (although its average error, MAE, is lower), because it ignores the fixed starting charge and over-predicts long trips with flat or capped fares.

Test RMSE of the best model by trip distance:

| Trip distance | RMSE |
|---|---|
| 0-2 miles | $3.01 |
| 2-5 miles | $2.87 |
| 5-10 miles | $5.10 |
| 10+ miles | $6.13 |

The model is least accurate on long trips, where fares depend on factors such as route, tolls and flat-rate airport fares (for example the $70 JFK fare visible in the fare-vs-distance chart).

## 📊 Visualizations
Each visualization includes a descriptive title, labelled axes and an interpretation based on the actual taxi trip data.
<table> <tr> <td><img src="output/chart/01_fare_distribution.png" width="100%"><br><sub>Fare Distribution</sub></td> <td><img src="output/chart/02_trip_distance_distribution.png" width="100%"><br><sub>Trip Distance Distribution</sub></td> </tr> <tr> <td><img src="output/chart/03_fare_vs_distance.png" width="100%"><br><sub>Fare vs Trip Distance</sub></td> <td><img src="output/chart/04_average_fare_by_hour.png" width="100%"><br><sub>Average Fare by Hour</sub></td> </tr> <tr> <td><img src="output/chart/05_demand_heatmap_hour_weekday.png" width="100%"><br><sub>Demand by Hour and Weekday</sub></td> <td><img src="output/chart/06_demand_by_borough.png" width="100%"><br><sub>Demand by Pickup Borough</sub></td> </tr> <tr> <td><img src="output/chart/07_tip_percentage_analysis.png" width="100%"><br><sub>Tip Percentage Analysis (Card Trips)</sub></td> <td><img src="output/chart/08_airport_vs_non_airport.png" width="100%"><br><sub>Airport vs Non-Airport Trips</sub></td> </tr> <tr> <td><img src="output/chart/09_trip_duration_distribution.png" width="100%"><br><sub>Trip Duration Distribution</sub></td> <td><img src="output/chart/10_payment_type_share.png" width="100%"><br><sub>Payment Type Share</sub></td> </tr> </table> 

## 🚕 NYC Taxi Operations Simulation (stage 8)

- The simulation visualizes taxi movements, passenger pickups, trip completion, revenue generation, waiting passengers, and hourly demand patterns.
- An interactive taxi operations simulation built with Matplotlib. Taxis cruise a simulated city grid, drive to waiting passengers and carry them to their destinations. 
- A control panel shows live trips, revenue, average fare, passenger wait time, demand by hour and fleet status.
- It uses the real data from this project for demand by hour, taxi speed by hour and a fare formula fitted to real distance and fare (fare = $6.75 + $3.63 per mile). The city layout and the length of a block (0.1 mile) are assumptions.

python nyc_taxi_analysis.py 8
python nyc_taxi_analysis.py 8 --save   (save the simulation as a GIF)
<!-- To show the simulation here: run "python nyc_taxi_analysis.py 8 --save", commit outputs/taxi_simulation.gif,
then delete the comment markers around the next line:
![Taxi simulation](outputs/taxi_simulation.gif)
-->
## Simulation features

- •	Animated taxi movements across a simulated city grid.
- •	Taxi states: cruising, heading to pickup, and carrying passengers.
- •	Dynamic trip completion and revenue tracking.
- •	Passenger waiting time and fleet status monitoring.
- •	Historical demand patterns by hour.
- •	Interactive controls for simulation speed, taxi count, and time.

### Morning Simulation

![NYC Taxi Morning Simulation](output/Simulation/Morning.png)

### Evening Simulation

![NYC Taxi Evening Simulation](output/Simulation/Evening.png)

### Animated Simulation

![NYC Taxi Operations Animation](taxi_simulation.gif)

*Note: This is a simulation based on historical trip patterns, not live taxi tracking.*

## Deliverables

- **Code**: nyc_taxi_analysis.py
- **Ten charts**: output/chart/
- **Cleaning log**: output/cleaning_log.csv
- **One-page summary of key findings and limitations**: output/summary_report.pdf
- **Full report (Word)**: NYC_Taxi_Analysis_Report.docx

## Limitations

- **Cash tips are not recorded**, so tip results describe credit-card trips only.
- **Tip percentage** is measured against the metered fare only (not tolls or surcharges), so it is higher than a tip calculated on the full bill.
- **Cleaning limits** (80 mph, 24 hours, 99.9th percentile) are judgement calls and can remove some genuine trips, for example very long airport journeys.
- **The model estimates rather than quotes a fare:** trip distance and duration are only known after a trip.
- **Three months of one year** cannot show seasonal patterns.
- **Hypothesis tests use a 500,000-trip random sample**, and with samples this large, p-values are tiny, so effect sizes matter more.
- **Not modelled:** traffic, weather, tolls and events. Zone IDs are treated as ordered numbers in the model.

## Future improvements

- Use a time-based train/test split (train on January-February, test on March).
- Encode zones as categories (for example with target encoding) instead of ordered numbers.
- Break down the zero or negative fare rows (R04) by payment type to confirm they are voids and disputes.
- Add geography: distance between zone centres and map visualizations.
- Add traffic and weather data.
- Build a model that can quote a fare before the trip starts, using estimated rather than actual distance.
- Extend the data to a full year to study seasonality.
- Replace the grid in the simulation with real taxi-zone geometry.

## Reproducibility
All random choices use a fixed seed (42). Every cleaning rule, test and model result is saved in the output folder, and the run time of each stage is recorded in output/runtime_log.csv.
