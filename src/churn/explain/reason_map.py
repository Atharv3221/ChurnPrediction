"""Hand-made mapping of stated churn reasons and model features to shared categories.

Used only to check SHAP explanations against the self-reported Churn Reason of test churners
(artifacts/churn_reasons.csv). Churn Reason is never a model feature. This is a weak check: the mapping below is a
judgement call and the reasons are self-reported.

Categories: price, competitor, product/service, support, other (reasons that no model feature could explain).
Features that fit no category map to "none".
"""
CATEGORIES = ["price", "competitor", "product/service", "support", "other"]
UNEXPLAINABLE = "other"

REASON_CATEGORY = {
    "Price too high": "price",
    "Extra data charges": "price",
    "Long distance charges": "price",
    "Lack of affordable download/upload speed": "price",
    "Competitor made better offer": "competitor",
    "Competitor had better devices": "competitor",
    "Competitor offered more data": "competitor",
    "Competitor offered higher download speeds": "competitor",
    "Network reliability": "product/service",
    "Product dissatisfaction": "product/service",
    "Service dissatisfaction": "product/service",
    "Limited range of services": "product/service",
    "Attitude of support person": "support",
    "Attitude of service provider": "support",
    "Poor expertise of phone support": "support",
    "Poor expertise of online support": "support",
    "Lack of self-service on Website": "support",
    "Moved": "other",
    "Deceased": "other",
    "Don't know": "other",
}

# No feature measures what competitors offer, so no feature maps to "competitor": churners who give a competitor
# reason cannot agree by construction. The report shows overall agreement with and without them.
FEATURE_CATEGORY = {
    # price: what the customer pays and how it changed
    "MonthlyCharges": "price", "AvgMonthlyCharge": "price", "ChargeIncrease": "price",
    # support: support-type add-ons
    "TechSupport": "support", "OnlineSecurity": "support",
    # product/service: the services the customer has
    "InternetService_Fiber_optic": "product/service", "InternetService_DSL": "product/service",
    "InternetService_No": "product/service", "FiberNoSupport": "product/service",
    "PhoneService": "product/service", "MultipleLines": "product/service",
    "OnlineBackup": "product/service", "DeviceProtection": "product/service",
    "StreamingTV": "product/service", "StreamingMovies": "product/service",
    "NumServices": "product/service", "NumAddonServices": "product/service",
    # none: demographics, tenure, contract, billing and payment
    "gender": "none", "SeniorCitizen": "none", "Partner": "none", "Dependents": "none", "LivesAlone": "none",
    "tenure": "none", "IsNewCustomer": "none", "LogTotalCharges": "none", "PaperlessBilling": "none",
    "IsAutoPayment": "none", "Contract_Month_to_month": "none", "Contract_One_year": "none",
    "Contract_Two_year": "none", "PaymentMethod_Bank_transfer_automatic": "none",
    "PaymentMethod_Credit_card_automatic": "none", "PaymentMethod_Electronic_check": "none",
    "PaymentMethod_Mailed_check": "none",
}
