"""Collect GitLab project ids matching ML-related keywords (unauthenticated API)."""
import json, sys, time, urllib.request, urllib.parse
KW = ["titanic","diabetes","churn","fraud detection","house price","heart disease","iris","loan prediction",
      "credit risk","breast cancer","machine learning","kaggle","classification","regression model",
      "scikit-learn","sklearn","random forest","xgboost","data science project","ml project",
      "sentiment analysis","spam","customer segmentation","stroke prediction","employee attrition",
      "sales forecasting","stock prediction","wine quality","mnist","diabetes prediction","predictive model",
      "imbalanced","smote","feature selection","logistic regression","decision tree","telco","insurance",
      "student performance","airbnb","bank marketing","heart failure","covid","weather prediction","energy consumption"]
from concurrent.futures import ThreadPoolExecutor
seen = {}
def one(kw):
    got = []
    for page in range(1, 11):
        q = urllib.parse.urlencode({"search": kw, "per_page": 100, "page": page, "simple": "true",
                                    "order_by": "last_activity_at"})
        try:
            with urllib.request.urlopen(f"https://gitlab.com/api/v4/projects?{q}", timeout=30) as r:
                data = json.load(r)
        except Exception as e:
            print("err", kw, page, e, file=sys.stderr, flush=True); time.sleep(5); continue
        for p in data:
            got.append({"id": p["id"], "path": p["path_with_namespace"], "url": p["http_url_to_repo"],
                                      "last_activity": p.get("last_activity_at"), "created": p.get("created_at"),
                                      "stars": p.get("star_count", 0), "forks": p.get("forks_count", 0), "keyword": kw})
        if len(data) < 100: break
    print(kw, len(got), file=sys.stderr, flush=True)
    return got
with ThreadPoolExecutor(6) as ex:
    for got in ex.map(one, KW):
        for p in got:
            seen.setdefault(p["id"], p)
json.dump(list(seen.values()), open(sys.argv[1], "w"), indent=0)
print("total", len(seen), file=sys.stderr)
