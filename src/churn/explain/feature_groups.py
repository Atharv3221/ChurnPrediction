"""Feature groups for grouped SHAP. Every model feature belongs to exactly one group.

Grouping sums the SHAP values of related features (for example the three contract one-hots), so a group's value is
its total contribution to a customer's log-odds. One-hot columns of the same variable often push in opposite
directions; summing them gives the effect of the variable as a whole.
"""
FEATURE_GROUPS = {
    "tenure/history": ["tenure", "LogTotalCharges", "IsNewCustomer", "AvgMonthlyCharge", "ChargeIncrease"],
    "monthly charge": ["MonthlyCharges"],
    "contract": ["Contract_Month_to_month", "Contract_One_year", "Contract_Two_year"],
    "internet": ["InternetService_DSL", "InternetService_Fiber_optic", "InternetService_No", "FiberNoSupport"],
    "payment": ["PaymentMethod_Bank_transfer_automatic", "PaymentMethod_Credit_card_automatic",
                "PaymentMethod_Electronic_check", "PaymentMethod_Mailed_check", "IsAutoPayment", "PaperlessBilling"],
    "add-on services": ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"],
    "streaming": ["StreamingTV", "StreamingMovies"],
    "phone": ["PhoneService", "MultipleLines"],
    "demographics": ["gender", "SeniorCitizen", "Partner", "Dependents", "LivesAlone"],
    "service counts": ["NumAddonServices", "NumServices"],
}

FEATURE_TO_GROUP = {f: g for g, feats in FEATURE_GROUPS.items() for f in feats}


def group_shap(values):
    """Sum per-feature SHAP values (DataFrame: rows x features) into one column per group, in FEATURE_GROUPS order.

    A group with none of its features present gets 0.
    """
    missing = set(values.columns) - set(FEATURE_TO_GROUP)
    if missing:
        raise KeyError(f"features without a group: {sorted(missing)}")
    return values.T.groupby(FEATURE_TO_GROUP).sum().T.reindex(columns=list(FEATURE_GROUPS), fill_value=0.0)
