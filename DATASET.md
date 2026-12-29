# IBM Telco Customer Churn

Source: [IBM Code Pattern, Predict Customer Churn using Watson Machine Learning and Jupyter Notebooks on Cloud Pak for Data](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d). [Download from Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and extract the ZIP.

The upstream [README license section](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d#license) names Apache License 2.0 for the code pattern and separately licensed third-party materials. See the repository's [LICENSE](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/LICENSE). We found no explicit CSV-specific redistribution terms, so Devloom Learn links to Kaggle for the download. The website and starter archive contain no copy of the CSV.

Rename `WA_Fn-UseC_-Telco-Customer-Churn.csv` to `Telco-Customer-Churn.csv` and place it alongside `train.py` in your Python working directory. The dataset has 7,043 data rows and 21 columns. The complete header is in `train.py`. The training code parses charges in memory and keeps all 7,043 records across training and test sets. Use the data for classroom analysis and keep the downloaded file unchanged.
