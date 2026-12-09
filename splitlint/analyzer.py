"""Static leakage analysis for Python scripts and notebooks.

The analysis is a light data-flow pass over the AST. Every assignment creates a new
version of a variable that records which earlier versions it was computed from. Calls
that matter for leakage are recorded as events:

* split events: train_test_split, cv.split(...), cross_val_score(...), GridSearchCV.fit
* fit events: .fit, .fit_transform, .fit_resample, sklearn.utils.resample
* apply events: .transform, .predict, .score and friends
* statistic events: whole-column .mean(), .std(), ... used to rewrite data

After a scope has been read, each fit and statistic is checked against the data that
flows into each split. Statements are read in order; branches and loop bodies are read
once, top to bottom. Calls into user-defined functions are not followed.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

from splitlint.rules import RULES
from splitlint.source import Block

SPLIT_FUNCS = {"train_test_split"}
CV_FUNCS = {
    "cross_val_score",
    "cross_validate",
    "cross_val_predict",
    "permutation_test_score",
    "learning_curve",
    "validation_curve",
}
SEARCHERS = {
    "GridSearchCV",
    "RandomizedSearchCV",
    "HalvingGridSearchCV",
    "HalvingRandomSearchCV",
    "BayesSearchCV",
}
SPLITTERS = {
    "KFold",
    "StratifiedKFold",
    "GroupKFold",
    "StratifiedGroupKFold",
    "RepeatedKFold",
    "RepeatedStratifiedKFold",
    "ShuffleSplit",
    "StratifiedShuffleSplit",
    "GroupShuffleSplit",
    "TimeSeriesSplit",
    "LeaveOneOut",
    "LeavePOut",
    "LeaveOneGroupOut",
    "LeavePGroupsOut",
    "PredefinedSplit",
}
SELECTORS = {
    "SelectKBest",
    "SelectPercentile",
    "SelectFpr",
    "SelectFdr",
    "SelectFwe",
    "GenericUnivariateSelect",
    "SelectFromModel",
    "RFE",
    "RFECV",
    "SequentialFeatureSelector",
    "VarianceThreshold",
}
RESAMPLERS = {
    "SMOTE",
    "SMOTENC",
    "SMOTEN",
    "ADASYN",
    "BorderlineSMOTE",
    "SVMSMOTE",
    "KMeansSMOTE",
    "RandomOverSampler",
    "NearMiss",
    "TomekLinks",
    "EditedNearestNeighbours",
    "SMOTEENN",
    "SMOTETomek",
    "ClusterCentroids",
}
TRANSFORMERS = {
    "StandardScaler",
    "MinMaxScaler",
    "MaxAbsScaler",
    "RobustScaler",
    "QuantileTransformer",
    "PowerTransformer",
    "KBinsDiscretizer",
    "SimpleImputer",
    "KNNImputer",
    "IterativeImputer",
    "TargetEncoder",
    "PCA",
    "KernelPCA",
    "IncrementalPCA",
    "TruncatedSVD",
    "FactorAnalysis",
    "FastICA",
    "NMF",
    "CountVectorizer",
    "TfidfVectorizer",
    "TfidfTransformer",
    "DictVectorizer",
    "ColumnTransformer",
}
# Transformers that learn nothing about the distribution of the data, or only the set
# of categories. Fitting them before the split leaks nothing a model can exploit.
STATELESS = {
    # Drops random rows of the majority class: the test set changes, but nothing is copied
    # or learned from it.
    "RandomUnderSampler",
    "LabelEncoder",
    "LabelBinarizer",
    "OneHotEncoder",
    "OrdinalEncoder",
    "MultiLabelBinarizer",
    "PolynomialFeatures",
    "FunctionTransformer",
    "Binarizer",
    "Normalizer",
    "HashingVectorizer",
    "SplineTransformer",
}
PIPELINES = {"Pipeline", "make_pipeline", "ImbPipeline"}
FIT_METHODS = {"fit", "fit_transform", "fit_resample", "fit_predict"}
APPLY_METHODS = {
    "transform",
    "predict",
    "predict_proba",
    "predict_log_proba",
    "decision_function",
    "score",
    "evaluate",
    "score_samples",
}
STAT_METHODS = {"mean", "std", "var", "median", "min", "max", "quantile", "mode"}
# np.mean(x), np.nanmedian(x), ...: the statistic is of the first argument.
STAT_FUNCS = STAT_METHODS | {
    "nanmean",
    "nanmedian",
    "nanstd",
    "nanvar",
    "nanmin",
    "nanmax",
    "percentile",
    "nanpercentile",
    "nanquantile",
    "average",
    "amin",
    "amax",
}
# sklearn.preprocessing functions that fit and transform in one call, column by column.
EARLY_STOP_KWARGS = {"early_stopping_rounds", "early_stopping", "callbacks", "n_iter_no_change"}
CONCAT_FUNCS = {"concat", "concatenate", "vstack", "hstack", "row_stack", "append"}
MODULE_ALIASES = {"np", "numpy", "pd", "pandas", "sklearn", "preprocessing", "scipy", "stats"}
# Marks a user function that rewrites its input with statistics of that input.
STAT_FIT = "<statistic>"
FIT_FUNCS = {"scale", "minmax_scale", "maxabs_scale", "robust_scale", "quantile_transform", "power_transform"}
EVAL_KWARGS = {"eval_set", "validation_data", "X_val", "eval_X"}
_NO_ROLE_TOKENS = {
    "size",
    "ratio",
    "frac",
    "fraction",
    "pct",
    "n",
    "len",
    "count",
    "num",
    "score",
    "scores",
    "acc",
    "accuracy",
    "loss",
    "error",
    "rmse",
    "mae",
    "mse",
    "auc",
    "r2",
    "metric",
    "metrics",
    "result",
    "results",
    "pred",
    "preds",
    "predictions",
    "split",
    "splits",
    "set",
    "sets",
}
_SPLITTER_NAME = re.compile(r"(cv|fold|kf|skf|splitter|split)", re.IGNORECASE)


@dataclass
class Version:
    id: int
    name: str
    deps: set[int]
    roles: set[str] = field(default_factory=set)
    cls: str | None = None
    column: str | None = None
    stat_of: set[int] = field(default_factory=set)
    prev: int | None = None
    # Built from both training and test data, e.g. pd.concat([train, test]).
    mixed: bool = False
    # An estimator constructed with an argument that depends on a loop variable.
    tuned: bool = False
    # An estimator configured to stop early or keep the best checkpoint.
    early_stop: bool = False
    # Indices or rows of one cross-validation fold.
    fold: bool = False
    # A list or dict of estimators.
    holds_models: bool = False


@dataclass
class Split:
    order: int
    block: Block
    line: int
    label: str
    inputs: set[int]
    internal_cv: bool = False
    outputs: set[int] = field(default_factory=set)


@dataclass
class Fit:
    order: int
    block: Block
    line: int
    col: int
    cls: str | None
    method: str
    receiver: str | None
    fitted: int
    data: set[int]
    eval_data: set[int]
    receiver_deps: set[int] = field(default_factory=set)
    via: str | None = None
    tuned: bool = False


@dataclass
class Apply:
    order: int
    block: Block
    line: int
    receiver: int
    args: set[int]


@dataclass
class StatUse:
    order: int
    block: Block
    line: int
    col: int
    target: int
    outside: set[int]
    receivers: set[int]
    method: str


@dataclass
class TargetFeature:
    order: int
    block: Block
    line: int
    col: int
    target: int
    columns: set[str]


@dataclass
class Finding:
    code: str
    block: Block
    line: int
    col: int
    message: str
    # "test" when the test score is affected; "validation" when only cross-validation or
    # a validation split carved out of the training data is affected.
    scope: str = "test"
    # Leakage type in the taxonomy of Yang et al. (ASE 2022): preprocessing, overlap or
    # multi-test. Set where the code alone does not decide it.
    kind: str | None = None

    @property
    def category(self) -> str:
        if self.kind:
            return self.kind
        if self.code in {"SL103", "SL104"}:
            return "overlap"
        if self.code == "SL202":
            return "multi-test"
        return "preprocessing"

    @property
    def location(self) -> str:
        return self.block.location(self.line)

    @property
    def rule(self):
        return RULES[self.code]


def _terminal_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _role_from_name(name: str) -> str | None:
    tokens = set(re.split(r"[_\d]+", name.lower())) - {""}
    if tokens & _NO_ROLE_TOKENS:
        return None
    if tokens & {"val", "valid", "validate", "validation", "dev", "eval", "cal", "calib", "calibration"}:
        return "val"
    if tokens & {"test", "holdout"}:
        return "test"
    if "train" in tokens:
        return "train"
    return None


def _call_class(node: ast.AST) -> str | None:
    """Return the estimator class created by an expression such as StandardScaler()."""
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    name = _terminal_name(func)
    if name in PIPELINES:
        return "Pipeline"
    if isinstance(func, ast.Attribute) and func.attr in {"fit", "set_params"}:
        return _call_class(func.value)
    if name and name[0].isupper():
        return name
    return None


def _axis_is_rows(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg == "axis" and isinstance(kw.value, ast.Constant):
            return kw.value.value in (1, "columns")
    return False


def _string_constants(node: ast.AST) -> set[str]:
    return {n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)}


def _is_stat_call(node: ast.AST) -> bool:
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)) or _axis_is_rows(node):
        return False
    if node.func.attr in STAT_METHODS:
        return True
    return node.func.attr in STAT_FUNCS and isinstance(node.func.value, ast.Name) and bool(node.args)


def _inside_compare(node: ast.AST) -> set[int]:
    """ids of nodes used in a comparison, such as the cutoff in df[df.date <= cutoff]."""
    inside: set[int] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Compare):
            inside |= {id(child) for child in ast.walk(n)}
    return inside


def _names_outside_stats(node: ast.AST) -> list[str]:
    names: list[str] = []

    def visit(n: ast.AST) -> None:
        if _is_stat_call(n):
            return
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            names.append(n.id)
        for child in ast.iter_child_nodes(n):
            visit(child)

    visit(node)
    return names


_FILL_METHODS = {"fillna", "replace", "clip", "where", "mask", "combine_first", "fill_null"}


def _transforming_nodes(node: ast.AST) -> set[int]:
    """ids of nodes whose value is written into the data: fill values and arithmetic operands."""
    inside: set[int] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in _FILL_METHODS:
            for arg in [*n.args, *(kw.value for kw in n.keywords)]:
                inside |= {id(c) for c in ast.walk(arg)}
        elif isinstance(n, ast.BinOp) and not (
            isinstance(n.left, ast.Constant) or isinstance(n.right, ast.Constant)
        ):
            inside |= {id(c) for c in ast.walk(n)}
        elif isinstance(n, ast.Call) and _terminal_name(n.func) in {"where", "clip"}:
            for arg in n.args[1:]:
                inside |= {id(c) for c in ast.walk(arg)}
    return inside


def _has_early_stop(node: ast.AST) -> bool:
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and any(kw.arg in EARLY_STOP_KWARGS for kw in n.keywords):
            return True
    return False


def _contains_groupby(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Attribute) and n.attr == "groupby" for n in ast.walk(node))


class Scope:
    """Data-flow state for one module or function body."""

    def __init__(self, analyzer: Analyzer) -> None:
        self.analyzer = analyzer
        self.versions: dict[int, Version] = {}
        self.current: dict[str, int] = {}
        # Common module aliases count as imports even when the import is not visible,
        # for example in a notebook cell run out of order or a snippet.
        self.imports: set[str] = set(MODULE_ALIASES)
        self.splits: list[Split] = []
        self.fits: list[Fit] = []
        self.applies: list[Apply] = []
        self.stats: list[StatUse] = []
        self.target_features: list[TargetFeature] = []
        self.target_columns: set[str] = set()
        self.target_versions: set[int] = set()
        self.block: Block | None = None
        self._stat_calls: list[tuple[ast.Call, set[int]]] = []
        # (loop variable versions, first order, last order) of loops over values that are
        # not a cross-validation split.
        self.loops: list[tuple[set[int], int, int]] = []
        self.loop_stack: list[set[int]] = []
        self.tuned_calls: set[int] = set()
        self.params: set[int] = set()

    # -- versions -----------------------------------------------------------------

    def _new(self, name: str, deps: set[int], roles: set[str] | None = None) -> Version:
        vid = self.analyzer.next_id()
        inherited: set[str] = set()
        for dep in deps:
            inherited |= self.versions[dep].roles
        mixed = any(self.versions[dep].mixed for dep in deps)
        if roles is None and "test" in inherited and inherited & {"train", "val"}:
            # Training and test data combined into one value: it no longer has a side.
            inherited = set()
            mixed = True
        version = Version(vid, name, set(deps), set(roles) if roles is not None else inherited)
        version.mixed = mixed and not version.roles
        self.versions[vid] = version
        return version

    def _lookup(self, name: str) -> set[int]:
        if name in self.imports:
            return set()
        if name not in self.current:
            version = self._new(name, set())
            role = _role_from_name(name)
            if role:
                version.roles = {role}
            self.current[name] = version.id
        return {self.current[name]}

    def _bind(self, name: str, deps: set[int], roles: set[str] | None = None) -> Version:
        version = self._new(name, deps, roles)
        version.prev = self.current.get(name)
        if roles is None:
            # A name such as X_train or test_df states the author's intent. It wins over
            # roles inherited from the values it was computed from.
            role = _role_from_name(name)
            if role:
                version.roles = {role}
        self.current[name] = version.id
        return version

    # -- statements ---------------------------------------------------------------

    def run(self, statements: list[ast.stmt]) -> None:
        for stmt in statements:
            self.statement(stmt)

    def statement(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                self.imports.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.analyzer.analyze_function(stmt, self.block, self.imports)
        elif isinstance(stmt, ast.ClassDef):
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.analyzer.analyze_function(item, self.block, self.imports)
        elif isinstance(stmt, ast.Assign):
            self.assign(stmt.targets, stmt.value, stmt)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            self.assign([stmt.target], stmt.value, stmt)
        elif isinstance(stmt, ast.AugAssign):
            deps = self.expr(stmt.value) | self.expr_target_deps(stmt.target)
            self.bind_target(stmt.target, deps, stmt.value, stmt)
        elif isinstance(stmt, ast.Expr):
            self.expression_statement(stmt)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._stat_calls = []
            deps = self.expr(stmt.iter)
            split = self.analyzer.split_by_node.get(id(stmt.iter))
            target = stmt.target
            if (
                split is None
                and isinstance(stmt.iter, ast.Call)
                and _terminal_name(stmt.iter.func) == "enumerate"
                and stmt.iter.args
                and isinstance(target, ast.Tuple)
                and len(target.elts) == 2
                and isinstance(target.elts[1], ast.Tuple)
            ):
                # for fold, (train_idx, test_idx) in enumerate(cv.split(X, y))
                split = self.analyzer.split_by_node.get(id(stmt.iter.args[0]))
                if split is not None:
                    self.bind_target(target.elts[0], set(), None, stmt)
                    target = target.elts[1]
            if split is not None and isinstance(target, ast.Tuple):
                split.outputs |= self.bind_split_outputs(target.elts, deps, fold=True)
                self.run(stmt.body)
            else:
                before = set(self.current.values())
                self.bind_target(stmt.target, deps, None, stmt)
                loop_vars = set(self.current.values()) - before
                if self._iterates_estimators(stmt.iter):
                    loop_vars = set()  # comparing models, not tuning one
                start = self.analyzer.next_order()
                self.loop_stack.append(loop_vars)
                self.run(stmt.body)
                self.loop_stack.pop()
                self.loops.append((loop_vars, start, self.analyzer.next_order()))
            self.run(stmt.orelse)
        elif isinstance(stmt, ast.If) and stmt.orelse:
            self.expr(stmt.test)
            before = dict(self.current)
            self.run(stmt.body)
            after_body = self.current
            self.current = dict(before)
            self.run(stmt.orelse)
            self._merge(after_body)
        elif isinstance(stmt, (ast.If, ast.While)):
            self.expr(stmt.test)
            self.run(stmt.body)
            self.run(stmt.orelse)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                deps = self.expr(item.context_expr)
                if item.optional_vars is not None:
                    self.bind_target(item.optional_vars, deps, None, stmt)
            self.run(stmt.body)
        elif isinstance(stmt, ast.Try) or type(stmt).__name__ == "TryStar":
            self.run(stmt.body)
            for handler in stmt.handlers:
                self.run(handler.body)
            self.run(stmt.orelse)
            self.run(stmt.finalbody)
        else:
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.expr):
                    self.expr(child)

    def _iterates_estimators(self, node: ast.AST) -> bool:
        """for clf in [lr, rf] or for name, clf in models.items(): a loop over models."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "items":
            node = node.func.value
        if isinstance(node, ast.Call) and _terminal_name(node.func) in {"zip", "enumerate"}:
            return any(self._iterates_estimators(arg) for arg in node.args)
        if isinstance(node, ast.Name) and node.id in self.current:
            version = self.versions[self.current[node.id]]
            return version.holds_models or bool(version.cls)
        if isinstance(node, (ast.List, ast.Tuple, ast.Dict)):
            elements = node.values if isinstance(node, ast.Dict) else node.elts
            for element in elements:
                if isinstance(element, (ast.Tuple, ast.List)) and element.elts:
                    element = element.elts[-1]
                if _call_class(element) or (
                    isinstance(element, ast.Name)
                    and element.id in self.current
                    and self.versions[self.current[element.id]].cls
                ):
                    return True
        return False

    def _is_tuned(self, node: ast.AST) -> bool:
        return any(id(n) in self.tuned_calls for n in ast.walk(node))

    def _merge(self, other: dict[str, int]) -> None:
        """Join the bindings of two branches of an if statement."""
        for name, vid in other.items():
            mine = self.current.get(name)
            if mine == vid:
                continue
            if mine is None:
                self.current[name] = vid
                continue
            first, second = self.versions[vid], self.versions[mine]
            version = self._new(name, {vid, mine})
            version.cls = first.cls if first.cls == second.cls else first.cls or second.cls
            version.column = first.column or second.column
            version.prev = second.prev
            self.current[name] = version.id

    def expression_statement(self, stmt: ast.Expr) -> None:
        self._stat_calls = []
        deps = self.expr(stmt.value)
        call = stmt.value
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)):
            return
        receiver = call.func.value
        root = receiver
        while isinstance(root, (ast.Subscript, ast.Attribute)):
            root = root.value
        inplace = any(
            kw.arg == "inplace" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in call.keywords
        )
        if (
            isinstance(root, ast.Name)
            and root.id not in self.imports
            and (inplace or call.func.attr in {"append", "extend", "update", "insert"})
        ):
            old = self.current.get(root.id)
            version = self._bind(root.id, deps)
            self.record_stat_use(stmt, version, call)
            if old is not None and old in self.versions:
                version.column = self.versions[old].column

    def expr_target_deps(self, target: ast.AST) -> set[int]:
        if isinstance(target, ast.Name):
            return self._lookup(target.id)
        return self.expr(target) if isinstance(target, ast.expr) else set()

    def assign(self, targets: list[ast.expr], value: ast.expr, stmt: ast.stmt) -> None:
        self._stat_calls = []
        deps = self.expr(value)
        split = self.analyzer.split_by_node.get(id(value))
        for target in targets:
            if (
                split is not None
                and split.label == "train_test_split"
                and isinstance(target, (ast.Tuple, ast.List))
            ):
                split.outputs |= self.bind_split_outputs(target.elts, deps)
            else:
                self.bind_target(target, deps, value, stmt)

    def bind_split_outputs(self, elements: list[ast.expr], deps: set[int], fold: bool = False) -> set[int]:
        bound: set[int] = set()
        for index, element in enumerate(elements):
            role = "train" if index % 2 == 0 else "test"
            if isinstance(element, ast.Name):
                role = _role_from_name(element.id) or role
            if isinstance(element, ast.Name):
                version = self._bind(element.id, deps, roles={role})
                version.fold = fold
                bound.add(version.id)
            else:
                self.bind_target(element, deps, None, None)
        return bound

    def bind_target(
        self, target: ast.AST, deps: set[int], value: ast.expr | None, stmt: ast.stmt | None
    ) -> None:
        if isinstance(target, ast.Name):
            manual = self.maybe_manual_split(target.id, value)
            version = self._bind(target.id, deps)
            if manual is not None:
                manual.outputs.add(version.id)
            if value is not None:
                version.tuned = self._is_tuned(value)
                version.early_stop = _has_early_stop(value)
                version.holds_models = isinstance(value, (ast.List, ast.Tuple, ast.Dict)) and (
                    self._iterates_estimators(value)
                )
                version.cls = _call_class(value)
                version.column = self._column_of(value)
                self.record_stat_use(stmt, version, value)
                self.record_target_feature(stmt, version, value)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self.bind_target(element, deps, None, stmt)
        elif isinstance(target, ast.Starred):
            self.bind_target(target.value, deps, None, stmt)
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            root = target
            while isinstance(root, (ast.Subscript, ast.Attribute)):
                if isinstance(root, ast.Subscript):
                    deps = deps | self.expr(root.slice)
                root = root.value
            if isinstance(root, ast.Name) and root.id not in self.imports:
                old = self._lookup(root.id)
                old_version = self.versions[next(iter(old))]
                version = self._bind(root.id, deps | old)
                version.cls = old_version.cls
                if value is not None:
                    self.record_stat_use(stmt, version, value)
                    self.record_target_feature(stmt, version, value)

    def _column_of(self, value: ast.expr) -> str | None:
        """Return the column name for y = df['col'] or y = df.pop('col')."""
        if isinstance(value, ast.Subscript):
            key = value.slice
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                return key.value
            if isinstance(key, ast.List) and len(key.elts) == 1:
                only = key.elts[0]
                if isinstance(only, ast.Constant) and isinstance(only.value, str):
                    return only.value
        if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
            if value.value.id not in self.imports and value.attr not in {"values", "T"}:
                return value.attr
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr in {"pop", "to_numpy"}
        ):
            if value.func.attr == "pop" and value.args:
                arg = value.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    return arg.value
            return self._column_of(value.func.value)
        if isinstance(value, ast.Attribute) and value.attr == "values":
            return self._column_of(value.value)
        return None

    def maybe_manual_split(self, name: str, value: ast.expr | None) -> Split | None:
        """Treat train = df.iloc[:800] or test = df[df.year == 2024] as a split of df."""
        if value is None or _role_from_name(name) is None:
            return
        if self.analyzer.split_by_node.get(id(value)) is not None:
            return
        node = value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr not in {"sample", "drop", "query", "head", "tail", "copy", "reset_index"}:
                return
            node = node.func.value
        if not isinstance(node, ast.Subscript):
            if not (isinstance(value, ast.Call) and isinstance(node, ast.Name)):
                return
        elif isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, (int, str)):
            return  # parts[0] or saved["X_test"] picks an element, it does not select rows
        root = node
        while isinstance(root, (ast.Subscript, ast.Attribute)):
            root = root.value
        if not isinstance(root, ast.Name) or root.id in self.imports or root.id not in self.current:
            return
        base = self.current[root.id]
        if self.versions[base].roles:
            return
        line = getattr(value, "lineno", 0)
        split = Split(self.analyzer.next_order(), self.block, line, "manual split", {base})
        self.splits.append(split)
        return split

    def record_stat_use(self, stmt: ast.stmt | None, version: Version, value: ast.expr) -> None:
        if stmt is None:
            return
        compared = _inside_compare(value)
        self._stat_calls = [(c, r) for c, r in self._stat_calls if id(c) not in compared]
        receivers: set[int] = set()
        for _call, recv in self._stat_calls:
            receivers |= recv
        compared_names = {n.id for n in ast.walk(value) if isinstance(n, ast.Name) and id(n) in compared}
        outside: set[int] = set()
        for name in _names_outside_stats(value):
            if name not in self.current:
                continue
            vid = self.current[name]
            if vid == version.id:
                vid = version.prev
            if vid is not None:
                outside.add(vid)
        stat_deps = []
        for dep in list(outside):
            stat_source = self.versions[dep].stat_of
            if stat_source and self.versions[dep].name in compared_names:
                outside.discard(dep)
            elif stat_source:
                receivers |= stat_source
                outside.discard(dep)
                stat_deps.append(dep)
        if not receivers:
            return
        if not outside:
            version.stat_of = receivers
            return
        # Only a statistic that rewrites values counts: an argument of fillna, replace or
        # clip, or an operand of arithmetic. date_range(df.t.min(), df.t.max()) or
        # np.zeros(y.max() + 1) use a statistic without moving the data towards it.
        transforming = _transforming_nodes(value)
        used_calls = [(c, r) for c, r in self._stat_calls if id(c) in transforming]
        used_names = {n.id for n in ast.walk(value) if isinstance(n, ast.Name) and id(n) in transforming}
        stat_deps = [d for d in stat_deps if self.versions[d].name in used_names]
        receivers = set()
        for _call, recv in used_calls:
            receivers |= recv
        for dep in stat_deps:
            receivers |= self.versions[dep].stat_of
        if not receivers:
            return
        self._stat_calls = used_calls
        if self._stat_calls:
            names = dict.fromkeys(f".{call.func.attr}()" for call, _ in self._stat_calls)
            method = f"{' and '.join(names)} of the full dataset"
        else:
            source = next((self.versions[n] for n in stat_deps if self.versions[n].stat_of), None)
            method = f"'{source.name}', a statistic of the full dataset," if source else "A statistic"
        self.stats.append(
            StatUse(
                self.analyzer.next_order(),
                self.block,
                stmt.lineno,
                stmt.col_offset,
                version.id,
                outside,
                receivers,
                method,
            )
        )

    def record_target_feature(self, stmt: ast.stmt | None, version: Version, value: ast.expr) -> None:
        if stmt is None or not _contains_groupby(value):
            return
        self.target_features.append(
            TargetFeature(
                self.analyzer.next_order(),
                self.block,
                stmt.lineno,
                stmt.col_offset,
                version.id,
                _string_constants(value),
            )
        )

    # -- expressions --------------------------------------------------------------

    def expr(self, node: ast.AST | None) -> set[int]:
        if node is None:
            return set()
        if isinstance(node, ast.Name):
            return self._lookup(node.id) if isinstance(node.ctx, ast.Load) else set()
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.Lambda):
            return set()
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            bound = {n.id for gen in node.generators for n in ast.walk(gen.target) if isinstance(n, ast.Name)}
            deps: set[int] = set()
            for n in ast.walk(node):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound:
                    deps |= self._lookup(n.id)
            return deps
        deps = set()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.expr, ast.keyword, ast.comprehension)):
                deps |= self.expr(child.value if isinstance(child, ast.keyword) else child)
        return deps

    def call(self, node: ast.Call) -> set[int]:
        func = node.func
        args = [self.expr(arg) for arg in node.args]
        kwargs = {kw.arg: self.expr(kw.value) for kw in node.keywords}
        all_args: set[int] = set().union(*args, *kwargs.values()) if (args or kwargs) else set()
        name = _terminal_name(func)
        line = node.lineno
        if self.loop_stack and all_args and name and (name[0].isupper() or name == "set_params"):
            loop_vars = set().union(*self.loop_stack)
            if self.ancestors(all_args) & loop_vars:
                self.tuned_calls.add(id(node))

        if isinstance(func, ast.Attribute):
            receiver_deps = self.expr(func.value)
            method = func.attr
            receiver_name = func.value.id if isinstance(func.value, ast.Name) else None
            if receiver_name in self.imports:
                receiver_name = None
            cls = None
            if receiver_name and receiver_name in self.current:
                cls = self.versions[self.current[receiver_name]].cls
            elif isinstance(func.value, ast.Call):
                cls = _call_class(func.value)
        else:
            receiver_deps = set()
            method = None
            receiver_name = None
            cls = None

        result = receiver_deps | all_args

        if name in CONCAT_FUNCS and node.args and not _axis_is_rows(node):
            parts = (
                [self.expr(e) for e in node.args[0].elts]
                if isinstance(node.args[0], (ast.List, ast.Tuple))
                else args
            )
            if method == "append" and receiver_deps:
                parts = [receiver_deps, *args]
            part_roles = [set().union(*(self.versions[v].roles for v in p)) if p else set() for p in parts]
            if any("test" in r for r in part_roles) and any(
                "test" not in r for r in part_roles if r is not None
            ):
                version = self._new("<combined>", result, roles=set())
                version.mixed = True
                return {version.id}

        # Splits ---------------------------------------------------------------------
        if name in SPLIT_FUNCS and not receiver_name:
            inputs = set().union(*args) if args else set()
            self.add_split(node, "train_test_split", inputs, args)
            return result
        if name in CV_FUNCS and (method is None or not receiver_name):
            data_args = args[1:] or [kwargs.get("X", set()), kwargs.get("y", set())]
            inputs = set().union(*data_args) if data_args else set()
            self.add_split(node, name, inputs, data_args, internal_cv=True)
            return result
        attr_receiver = None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Attribute):
            attr_receiver = func.value.attr
        if method == "split" and (
            cls in SPLITTERS
            or (cls is None and receiver_name and _SPLITTER_NAME.search(receiver_name))
            or (attr_receiver and _SPLITTER_NAME.search(attr_receiver))
        ):
            inputs = set().union(*args) if args else set()
            self.add_split(node, f"{cls or receiver_name}.split", inputs, args)
            return result

        # Fits -----------------------------------------------------------------------
        if method in FIT_METHODS:
            if cls in SEARCHERS or cls == "RFECV" or (cls or "").endswith("SearchCV"):
                inputs = set().union(*args) if args else set()
                self.add_split(node, f"{cls}.fit", inputs, args, internal_cv=True)
                if cls == "RFECV":
                    self.add_fit(node, cls, method, receiver_name, receiver_deps, args, kwargs)
                return result | self._refit_receiver(receiver_name, receiver_deps, all_args)
            fitted = self.add_fit(node, cls, method, receiver_name, receiver_deps, args, kwargs)
            return all_args | {fitted}
        without_replacement = any(
            kw.arg == "replace" and isinstance(kw.value, ast.Constant) and kw.value.value is False
            for kw in node.keywords
        )
        if method is None and name == "resample" and not without_replacement:
            fitted = self.add_fit(node, "resample", "resample", None, set(), args, kwargs)
            return result | {fitted}
        if (
            name in FIT_FUNCS
            and args
            and (method is None or (isinstance(func.value, ast.Name) and func.value.id in self.imports))
        ):
            fitted = self.add_fit(node, f"{name}", "()", None, set(), args[:1], {})
            return result | {fitted}
        if method is None and name in self.analyzer.fitting_functions and args:
            cls, fit_method = self.analyzer.fitting_functions[name]
            fitted = self.add_fit(node, cls, fit_method, None, set(), args, kwargs, via=name)
            return result | {fitted}

        # Applications -----------------------------------------------------------------
        if method in APPLY_METHODS and receiver_deps:
            for receiver in receiver_deps:
                self.applies.append(Apply(self.analyzer.next_order(), self.block, line, receiver, all_args))
        if method in STAT_METHODS and not _axis_is_rows(node) and receiver_deps:
            self._stat_calls.append((node, receiver_deps))
        elif (
            method in STAT_FUNCS
            and not receiver_deps
            and isinstance(func.value, ast.Name)
            and args
            and args[0]
            and not _axis_is_rows(node)
        ):
            self._stat_calls.append((node, args[0]))
        return result

    def _refit_receiver(self, receiver_name: str | None, receiver_deps: set[int], data: set[int]) -> set[int]:
        if not receiver_name:
            return set()
        cls = self.versions[self.current[receiver_name]].cls if receiver_name in self.current else None
        version = self._bind(receiver_name, receiver_deps | data)
        version.cls = cls
        return {version.id}

    def add_split(
        self, node: ast.Call, label: str, inputs: set[int], args: list[set[int]], internal_cv: bool = False
    ) -> None:
        split = Split(self.analyzer.next_order(), self.block, node.lineno, label, inputs, internal_cv)
        self.splits.append(split)
        self.analyzer.split_by_node[id(node)] = split
        if len(args) >= 2:
            self.target_versions |= args[-1] if label == "train_test_split" else args[1]

    def add_fit(
        self,
        node: ast.Call,
        cls: str | None,
        method: str,
        receiver_name: str | None,
        receiver_deps: set[int],
        args: list[set[int]],
        kwargs: dict[str | None, set[int]],
        via: str | None = None,
    ) -> int:
        data: set[int] = set().union(*args) if args else set()
        for key in ("X", "y", "x"):
            data |= kwargs.get(key, set())
        eval_data: set[int] = set()
        for key in EVAL_KWARGS:
            eval_data |= kwargs.get(key, set())
        # Data passed only to watch the loss leaks nothing. It does when it decides when to
        # stop or which checkpoint to keep.
        stops = any(kw.arg in EARLY_STOP_KWARGS for kw in node.keywords)
        if isinstance(node.func, ast.Attribute):
            stops = stops or _has_early_stop(node.func.value)
            if receiver_name and receiver_name in self.current:
                stops = stops or self.versions[self.current[receiver_name]].early_stop
        if not stops:
            eval_data = set()
        tuned = False
        if isinstance(node.func, ast.Attribute):
            tuned = self._is_tuned(node.func.value)
            if receiver_name and receiver_name in self.current:
                tuned = tuned or self.versions[self.current[receiver_name]].tuned
        # A fitted estimator carries no train/test role of its own. Leaks through it are
        # reported where it is fitted, not again wherever its output is used.
        if receiver_name:
            version = self._bind(receiver_name, receiver_deps | data, roles=set())
        else:
            version = self._new("<fitted>", receiver_deps | data, roles=set())
        version.cls = cls
        self.fits.append(
            Fit(
                self.analyzer.next_order(),
                self.block,
                node.lineno,
                node.col_offset,
                cls,
                method,
                receiver_name,
                version.id,
                data,
                eval_data,
                set(receiver_deps),
                via,
                tuned,
            )
        )
        version.tuned = tuned
        return version.id

    # -- checks -------------------------------------------------------------------

    def ancestors(self, roots: set[int]) -> set[int]:
        seen: set[int] = set()
        stack = list(roots)
        while stack:
            vid = stack.pop()
            if vid in seen:
                continue
            seen.add(vid)
            stack.extend(self.versions[vid].deps)
        return seen

    def descendants_applied_to_test(
        self, fitted: int, after: int, only: set[int] | None = None
    ) -> Apply | None:
        """The first later use of a fitted object on test data. With only, the test data must
        be computed from one of those versions, i.e. the same test rows the fit has seen."""
        refits = {fit.fitted for fit in self.fits}
        for apply in self.applies:
            if apply.order <= after:
                continue
            receiver = self.versions[apply.receiver]
            fit_cls = self.versions[fitted].cls
            alias = fitted in receiver.deps and fit_cls is not None and receiver.cls == fit_cls
            if apply.receiver != fitted and (not alias or apply.receiver in refits):
                continue  # not this fit, or the estimator has been refitted since
            if not any("test" in self.versions[a].roles for a in apply.args):
                continue
            if only is not None and not (self.ancestors(apply.args) & only):
                continue
            return apply
        return None

    def _test_versions_in(self, data: set[int]) -> set[int]:
        return {v for v in self.ancestors(data) if "test" in self.versions[v].roles}

    def check(self) -> list[Finding]:
        findings: list[Finding] = []
        upstream = {id(split): self.ancestors(split.inputs) for split in self.splits}
        for column_source in self.target_versions:
            for vid in self.ancestors({column_source}):
                column = self.versions[vid].column
                if column:
                    self.target_columns.add(column)
                    break

        for fit in self.fits:
            if fit.cls in STATELESS:
                # Learns nothing, or only the set of categories. An encoder refitted on test
                # data is an encoding bug, but it leaks nothing.
                continue
            test_data = {v for v in fit.data if "test" in self.versions[v].roles}
            test_eval = {v for v in fit.eval_data if "test" in self.versions[v].roles}
            train_data = {v for v in fit.data if self.versions[v].roles & {"train", "val"}}
            if test_data and train_data and not test_eval and self._code_for(fit) == "SL104":
                # A model refitted on train and test together is the usual last step after
                # evaluation. It only leaks if that model is scored on the test set again.
                applied = self.descendants_applied_to_test(fit.fitted, fit.order, only=test_data)
                if applied is not None:
                    findings.append(self._fit_on_test(fit, test_data, test_eval))
                continue
            if test_data or test_eval:
                findings.append(self._fit_on_test(fit, test_data, test_eval))
                continue
            data_roles: set[str] = set()
            for v in fit.data:
                data_roles |= self.versions[v].roles
            mixed = [v for v in fit.data if self.versions[v].mixed]
            if mixed and not data_roles:
                seen_test = self._test_versions_in(set(mixed))
                applied = self.descendants_applied_to_test(fit.fitted, fit.order, only=seen_test)
                if applied is not None or self._code_for(fit) != "SL104":
                    findings.append(self._fit_on_mixed(fit, self.versions[mixed[0]].name, applied))
                    continue
            found = False
            for split in self.splits:
                pre = upstream[id(split)]
                if not (fit.data & pre) or data_roles:
                    continue
                if fit.order < split.order and fit.fitted in pre:
                    findings.append(self._fit_before_split(fit, split))
                    found = True
                    break
                # The test rows it is applied to must come from this split. Refitting on all
                # training data and predicting a separate test file is the normal last step.
                parts = set().union(*(t.outputs for t in self.splits if t.inputs & split.inputs))
                applied = self.descendants_applied_to_test(fit.fitted, fit.order, only=parts)
                if applied is not None and not split.internal_cv:
                    findings.append(self._fit_on_full_data(fit, split, applied))
                    found = True
                    break
            if found or data_roles != {"train"} or self._code_for(fit) == "SL104":
                continue
            # Fitted on the whole training set, which is then split again for validation
            # or cross-validation: the held-out folds have been seen by the transformer.
            for split in self.splits:
                if split.order > fit.order and fit.fitted in upstream[id(split)]:
                    finding = self._fit_before_split(fit, split, validation=True)
                    findings.append(finding)
                    break

        findings.extend(self._select_on_test())

        for stat in self.stats:
            receiver_roles: set[str] = set()
            for v in stat.receivers:
                receiver_roles |= self.versions[v].roles
            if (
                receiver_roles == {"test"}
                and "test" in self.versions[stat.target].roles
                and self.versions[stat.target].prev is not None
                and self._feeds_model(stat.target, stat.order)
            ):
                names = sorted({self.versions[v].name for v in stat.receivers})
                findings.append(
                    Finding(
                        "SL201",
                        stat.block,
                        stat.line,
                        stat.col,
                        f"{self._stat_name(stat)} computed on test data ({', '.join(names)}) "
                        f"{'are' if ' and ' in stat.method else 'is'} used to transform the test set.",
                        kind="preprocessing",
                    )
                )
                continue
            if receiver_roles:
                continue
            for split in self.splits:
                pre = upstream[id(split)]
                if not (stat.receivers & pre):
                    continue
                verb = "are" if " and " in stat.method else "is"
                if stat.order < split.order and stat.target in pre and stat.outside & pre:
                    message = (
                        f"{stat.method} {verb} used to transform it before the split "
                        f"({split.label}, {self._where(split)})."
                    )
                elif stat.order > split.order and self.versions[stat.target].roles:
                    message = (
                        f"{stat.method} {verb} applied to {self.versions[stat.target].name} "
                        f"after the split ({split.label}, {self._where(split)})."
                    )
                else:
                    continue
                message = message[0].upper() + message[1:]
                findings.append(Finding("SL301", stat.block, stat.line, stat.col, message))
                break

        for feature in self.target_features:
            columns = feature.columns & self.target_columns
            if not columns:
                continue
            for split in self.splits:
                pre = upstream[id(split)]
                if feature.order < split.order and feature.target in pre:
                    column = sorted(columns)[0]
                    findings.append(
                        Finding(
                            "SL302",
                            feature.block,
                            feature.line,
                            feature.col,
                            f"Feature built from the target column '{column}' with groupby before "
                            f"the split ({split.label}, {self._where(split)}).",
                        )
                    )
                    break
        # A groupby mean of the target is reported once, as SL302.
        encoded = {(id(f.block), f.line) for f in findings if f.code == "SL302"}
        return [f for f in findings if not (f.code == "SL301" and (id(f.block), f.line) in encoded)]

    def _where(self, split: Split) -> str:
        if split.block is not None and split.block.cell is not None:
            return f"cell {split.block.cell}, line {split.line}"
        return f"line {split.line}"

    def _describe(self, fit: Fit) -> str:
        if fit.cls == "resample":
            text = "resample()"
        elif fit.method == "()":
            text = f"{fit.cls}()"
        elif fit.cls == STAT_FIT:
            text = f"{fit.method}"
        else:
            owner = fit.cls or fit.receiver or "estimator"
            text = f"{owner}.{fit.method}()"
        if fit.via and fit.cls == STAT_FIT:
            text = f"{fit.via}(), which uses {text} of its input,"
        elif fit.via:
            text = f"{fit.via}(), which calls {text},"
        return text

    @staticmethod
    def _code_for(fit: Fit) -> str:
        if fit.method in {"fit_resample", "resample"} or fit.cls in RESAMPLERS:
            return "SL103"
        if fit.cls in FIT_FUNCS:
            return "SL101"
        if fit.cls == STAT_FIT:
            return "SL301"
        if fit.cls in SELECTORS:
            return "SL102"
        if fit.method == "fit_transform" or fit.cls in TRANSFORMERS:
            return "SL101"
        if fit.cls and fit.cls.endswith(("Scaler", "Imputer", "Encoder", "Vectorizer", "Transformer")):
            return "SL101"
        return "SL104"

    def _fit_before_split(self, fit: Fit, split: Split, validation: bool = False) -> Finding:
        code = self._code_for(fit)
        verb = "cross-validation" if split.internal_cv else "the split"
        if validation:
            names = sorted({self.versions[v].name for v in fit.data if self.versions[v].roles})
            verb = (
                "cross-validation"
                if split.internal_cv or split.label != "train_test_split"
                else ("a validation split")
            )
            return Finding(
                code,
                fit.block,
                fit.line,
                fit.col,
                f"{self._describe(fit)} learns from the whole training set ({', '.join(names)}) before "
                f"{verb} ({split.label}, {self._where(split)}), so validation scores are optimistic.",
                scope="validation",
            )
        return Finding(
            code,
            fit.block,
            fit.line,
            fit.col,
            f"{self._describe(fit)} learns from data before {verb} ({split.label}, {self._where(split)}).",
        )

    def _fit_on_mixed(self, fit: Fit, name: str, applied: Apply | None) -> Finding:
        code = "SL104" if self._code_for(fit) == "SL104" else "SL201"
        what = (
            "training and test data stacked together"
            if name.startswith("<")
            else (f"{name}, which combines training and test data")
        )
        tail = "."
        if applied is not None:
            tail = f", and then applied to test data on {self._apply_where(applied)}."
        return Finding(
            code,
            fit.block,
            fit.line,
            fit.col,
            f"{self._describe(fit)} is fitted on {what}{tail}",
            kind="overlap" if code == "SL104" else "preprocessing",
        )

    @staticmethod
    def _stat_name(stat: StatUse) -> str:
        if stat.method.startswith("'"):
            return stat.method.split(",")[0]
        return stat.method.replace(" of the full dataset", "")

    def _feeds_model(self, vid: int, after: int) -> bool:
        """True when vid, or a value computed from it, is later passed to a model or transformer."""
        for apply in self.applies:
            if apply.order > after and vid in self.ancestors(apply.args):
                return True
        for fit in self.fits:
            if fit.order > after and vid in self.ancestors(fit.data):
                return True
        return False

    def _select_on_test(self) -> list[Finding]:
        """SL202: a loop over settings fits a model and scores each one on the test set."""
        findings: list[Finding] = []
        for loop_vars, start, end in self.loops:
            if not loop_vars:
                continue
            for fit in self.fits:
                if not (start < fit.order < end) or fit.cls in STATELESS:
                    continue
                if self._code_for(fit) != "SL104":
                    continue
                if any(self.versions[v].roles & {"test"} for v in fit.data):
                    continue
                if not fit.tuned:
                    continue
                applied = self.descendants_applied_to_test(fit.fitted, fit.order)
                if applied is None or applied.order > end:
                    continue
                if any(self.versions[v].fold for v in self.ancestors(applied.args)):
                    continue  # scored on a cross-validation fold, which is what tuning should use
                names = sorted({self.versions[v].name for v in loop_vars})
                findings.append(
                    Finding(
                        "SL202",
                        fit.block,
                        fit.line,
                        fit.col,
                        f"{self._describe(fit)} is refitted for each value of {', '.join(names)} and "
                        f"each fit is scored on test data ({self._apply_where(applied)}). Choosing "
                        "among them by that score makes the test score optimistic.",
                    )
                )
                break
        return findings

    @staticmethod
    def _apply_where(applied: Apply) -> str:
        if applied.block is not None and applied.block.cell is not None:
            return f"cell {applied.block.cell}, line {applied.line}"
        return f"line {applied.line}"

    def _fit_on_full_data(self, fit: Fit, split: Split, applied: Apply) -> Finding:
        code = self._code_for(fit)
        where = f"line {applied.line}"
        if applied.block is not None and applied.block.cell is not None:
            where = f"cell {applied.block.cell}, line {applied.line}"
        return Finding(
            code,
            fit.block,
            fit.line,
            fit.col,
            f"{self._describe(fit)} is fitted on the full dataset, which is split at "
            f"{self._where(split)}, and then applied to test data on {where}.",
        )

    def _fit_on_test(self, fit: Fit, test_data: set[int], test_eval: set[int]) -> Finding:
        names = sorted({self.versions[v].name for v in test_data | test_eval})
        if test_data:
            detail = f"is fitted on test data ({', '.join(names)})"
        else:
            detail = f"uses test data ({', '.join(names)}) for early stopping or validation"
        if not test_data:
            kind = "multi-test"
        elif self._code_for(fit) == "SL104":
            kind = "overlap"
        else:
            kind = "preprocessing"
        if fit.via and test_data:
            detail = f"runs on test data ({', '.join(names)})"
        return Finding("SL201", fit.block, fit.line, fit.col, f"{self._describe(fit)} {detail}.", kind=kind)


class Analyzer:
    """Analyse the blocks of one file and collect findings."""

    def __init__(self) -> None:
        self._ids = 0
        self._order = 0
        self.split_by_node: dict[int, Split] = {}
        self.findings: list[Finding] = []
        # Functions that fit a transformer or resampler on one of their arguments, so a
        # call to them is treated as a fit: name -> (class, method).
        self.fitting_functions: dict[str, tuple[str | None, str]] = {}

    def next_id(self) -> int:
        self._ids += 1
        return self._ids

    def next_order(self) -> int:
        self._order += 1
        return self._order

    def analyze(self, blocks: list[Block]) -> list[Finding]:
        module = Scope(self)
        for block in blocks:
            if block.tree is None:
                continue
            module.block = block
            module.run(block.tree.body)
        self.findings.extend(module.check())
        return self._filter(self.findings)

    def analyze_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef, block: Block | None, imports: set[str]
    ) -> None:
        scope = Scope(self)
        scope.block = block
        scope.imports = set(imports)
        arguments = node.args
        param_names = {a.arg for a in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]}
        for arg in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]:
            if arg.arg in {"self", "cls"}:
                continue
            scope.params |= scope._lookup(arg.arg)
        scope.run(node.body)
        self.findings.extend(scope.check())
        for fit in scope.fits:
            if fit.cls in STATELESS or Scope._code_for(fit) == "SL104" or fit.via:
                continue
            if any(self.versions_have_role(scope, v) for v in fit.data):
                continue
            if scope.ancestors(fit.data) & scope.params:
                self.fitting_functions[node.name] = (fit.cls, fit.method)
                return
        for stat in scope.stats:
            if any(scope.versions[v].roles for v in stat.receivers):
                continue
            if scope.versions[stat.target].prev is None:
                continue  # builds a new value, such as a one-hot matrix, rather than rewriting data
            if scope.versions[stat.target].name not in param_names:
                continue  # summarises something computed inside, e.g. features of one audio file
            if scope.ancestors(stat.receivers) & scope.params:
                self.fitting_functions[node.name] = (STAT_FIT, stat.method.split(" of ")[0])
                return

    @staticmethod
    def versions_have_role(scope: Scope, vid: int) -> bool:
        return bool(scope.versions[vid].roles)

    @staticmethod
    def _filter(findings: list[Finding]) -> list[Finding]:
        unique: dict[tuple, Finding] = {}
        for finding in findings:
            suppressed = finding.block.suppressions.get(finding.line, False)
            if suppressed is None or (suppressed and finding.code in suppressed):
                continue
            key = (id(finding.block), finding.line, finding.code)
            unique.setdefault(key, finding)
        return sorted(unique.values(), key=lambda f: (f.block.cell or 0, f.line, f.col, f.code))


def analyze_blocks(blocks: list[Block]) -> list[Finding]:
    return Analyzer().analyze(blocks)
