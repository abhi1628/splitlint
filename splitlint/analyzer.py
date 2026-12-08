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
    "RandomUnderSampler",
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


@dataclass
class Split:
    order: int
    block: Block
    line: int
    label: str
    inputs: set[int]
    internal_cv: bool = False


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
    if tokens & {"val", "valid", "validation", "dev", "eval", "cal", "calib", "calibration"}:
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
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in STAT_METHODS
        and not _axis_is_rows(node)
    )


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


def _contains_groupby(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Attribute) and n.attr == "groupby" for n in ast.walk(node))


class Scope:
    """Data-flow state for one module or function body."""

    def __init__(self, analyzer: Analyzer) -> None:
        self.analyzer = analyzer
        self.versions: dict[int, Version] = {}
        self.current: dict[str, int] = {}
        self.imports: set[str] = set()
        self.splits: list[Split] = []
        self.fits: list[Fit] = []
        self.applies: list[Apply] = []
        self.stats: list[StatUse] = []
        self.target_features: list[TargetFeature] = []
        self.target_columns: set[str] = set()
        self.target_versions: set[int] = set()
        self.block: Block | None = None
        self._stat_calls: list[tuple[ast.Call, set[int]]] = []

    # -- versions -----------------------------------------------------------------

    def _new(self, name: str, deps: set[int], roles: set[str] | None = None) -> Version:
        vid = self.analyzer.next_id()
        inherited: set[str] = set()
        for dep in deps:
            inherited |= self.versions[dep].roles
        version = Version(vid, name, set(deps), set(roles) if roles is not None else inherited)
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
        if roles is None and deps:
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
            if split is not None and isinstance(stmt.target, ast.Tuple):
                self.bind_split_outputs(stmt.target.elts, deps)
            else:
                self.bind_target(stmt.target, deps, None, stmt)
            self.run(stmt.body)
            self.run(stmt.orelse)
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
                self.bind_split_outputs(target.elts, deps)
            else:
                self.bind_target(target, deps, value, stmt)

    def bind_split_outputs(self, elements: list[ast.expr], deps: set[int]) -> None:
        for index, element in enumerate(elements):
            role = "train" if index % 2 == 0 else "test"
            if isinstance(element, ast.Name):
                role = _role_from_name(element.id) or role
            if isinstance(element, ast.Name):
                self._bind(element.id, deps, roles={role})
            else:
                self.bind_target(element, deps, None, None)

    def bind_target(
        self, target: ast.AST, deps: set[int], value: ast.expr | None, stmt: ast.stmt | None
    ) -> None:
        if isinstance(target, ast.Name):
            self.maybe_manual_split(target.id, value)
            version = self._bind(target.id, deps)
            if value is not None:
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

    def maybe_manual_split(self, name: str, value: ast.expr | None) -> None:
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
        elif isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
            return  # parts[0] picks an element, it does not select rows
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
        if method == "split" and (
            cls in SPLITTERS or (cls is None and receiver_name and _SPLITTER_NAME.search(receiver_name))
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
        if method is None and name == "resample":
            fitted = self.add_fit(node, "resample", "resample", None, set(), args, kwargs)
            return result | {fitted}

        # Applications -----------------------------------------------------------------
        if method in APPLY_METHODS and receiver_deps:
            for receiver in receiver_deps:
                self.applies.append(Apply(self.analyzer.next_order(), self.block, line, receiver, all_args))
        if method in STAT_METHODS and not _axis_is_rows(node) and receiver_deps:
            self._stat_calls.append((node, receiver_deps))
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
    ) -> int:
        data: set[int] = set().union(*args) if args else set()
        for key in ("X", "y", "x"):
            data |= kwargs.get(key, set())
        eval_data: set[int] = set()
        for key in EVAL_KWARGS:
            eval_data |= kwargs.get(key, set())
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
            )
        )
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

    def descendants_applied_to_test(self, fitted: int, after: int) -> Apply | None:
        for apply in self.applies:
            if apply.order <= after:
                continue
            receiver = self.versions[apply.receiver]
            fit_cls = self.versions[fitted].cls
            alias = fitted in receiver.deps and fit_cls is not None and receiver.cls == fit_cls
            if apply.receiver != fitted and not alias:
                continue
            if any("test" in self.versions[a].roles for a in apply.args):
                return apply
        return None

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
            test_data = {v for v in fit.data if "test" in self.versions[v].roles}
            test_eval = {v for v in fit.eval_data if "test" in self.versions[v].roles}
            if test_data or test_eval:
                findings.append(self._fit_on_test(fit, test_data, test_eval))
                continue
            if fit.cls in STATELESS:
                continue
            data_with_roles = {v for v in fit.data if self.versions[v].roles}
            for split in self.splits:
                pre = upstream[id(split)]
                if not (fit.data & pre) or data_with_roles:
                    continue
                if fit.order < split.order and fit.fitted in pre:
                    findings.append(self._fit_before_split(fit, split))
                    break
                applied = self.descendants_applied_to_test(fit.fitted, fit.order)
                if applied is not None:
                    findings.append(self._fit_on_full_data(fit, split, applied))
                    break

        for stat in self.stats:
            if any(self.versions[v].roles for v in stat.receivers):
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
            return "resample()"
        owner = fit.cls or fit.receiver or "estimator"
        return f"{owner}.{fit.method}()"

    @staticmethod
    def _code_for(fit: Fit) -> str:
        if fit.method in {"fit_resample", "resample"} or fit.cls in RESAMPLERS:
            return "SL103"
        if fit.cls in SELECTORS:
            return "SL102"
        if fit.method == "fit_transform" or fit.cls in TRANSFORMERS:
            return "SL101"
        if fit.cls and fit.cls.endswith(("Scaler", "Imputer", "Encoder", "Vectorizer", "Transformer")):
            return "SL101"
        return "SL104"

    def _fit_before_split(self, fit: Fit, split: Split) -> Finding:
        code = self._code_for(fit)
        verb = "cross-validation" if split.internal_cv else "the split"
        return Finding(
            code,
            fit.block,
            fit.line,
            fit.col,
            f"{self._describe(fit)} learns from data before {verb} ({split.label}, {self._where(split)}).",
        )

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
        return Finding("SL201", fit.block, fit.line, fit.col, f"{self._describe(fit)} {detail}.")


class Analyzer:
    """Analyse the blocks of one file and collect findings."""

    def __init__(self) -> None:
        self._ids = 0
        self._order = 0
        self.split_by_node: dict[int, Split] = {}
        self.findings: list[Finding] = []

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
        scope.run(node.body)
        self.findings.extend(scope.check())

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
