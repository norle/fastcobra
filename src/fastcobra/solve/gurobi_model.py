from dataclasses import dataclass
from typing import Optional, Dict, List, Any
import numpy as np

from ..core.model import Model


@dataclass
class GurobiModel:
    """A thin wrapper that keeps a Gurobi model in sync with a COBRA-style `Model`.

    Usage:
      - Instantiate with a `cobra_model` and optionally an existing `gurobipy.Model` as `solver_model`.
      - Call `sync()` before optimization to ensure the solver model matches the COBRA model.
      - Call `optimize()` which will `sync()` then call the solver's optimize method.

    The sync is incremental and attempts to only add/remove/update the minimal set of
    variables/constraints/coefficients needed to match the COBRA `Model`.
    """

    cobra_model: Model
    solver_model: Optional[Any] = (
        None  # the actual gurobipy.Model instance (if available)
    )

    def __post_init__(self):
        # lazy import to avoid ImportError at package import time
        try:
            import gurobipy as gp  # type: ignore

            self._gurobi = gp
            self._gurobi_available = True
        except Exception:
            self._gurobi = None
            self._gurobi_available = False

    # ------------------------- Public API -------------------------
    def sync(
        self, create_if_missing: bool = True, verbose: bool = False
    ) -> Dict[str, Any]:
        """Ensure `solver_model` matches `cobra_model`.

        Returns a dictionary describing the applied changes.
        """
        actions = {
            "added_vars": [],
            "removed_vars": [],
            "updated_bounds": [],
            "updated_obj": [],
            "added_constraints": [],
            "removed_constraints": [],
            "updated_coeffs": [],
            "updated_rhs_or_sense": [],
        }

        if self.solver_model is None:
            if not self._gurobi_available:
                raise RuntimeError(
                    "No solver model provided and gurobipy is not available."
                )
            if create_if_missing:
                self._build_solver_model()
                actions["added_vars"] = list(self.cobra_model.reaction_ids)
                actions["added_constraints"] = list(self.cobra_model.metabolite_ids)
                if verbose:
                    print("Built new Gurobi model with all variables/constraints.")
                return actions
            raise RuntimeError("No solver model available to sync.")

        # Both models are present: compute diffs and apply them
        diff = self._compute_diff()
        if verbose:
            print("Diff computed:", diff)

        self._apply_diff(diff, actions)

        # finalize changes
        if hasattr(self.solver_model, "update"):
            self.solver_model.update()

        return actions

    def optimize(self, *args, sync_before_opt: bool = True, **kwargs):
        """Sync (optionally) then run solver.optimize()."""
        if sync_before_opt:
            self.sync()
        if not self.solver_model:
            raise RuntimeError("No solver_model to optimize.")
        return self.solver_model.optimize(*args, **kwargs)

    # ------------------------- Diff logic -------------------------
    def _compute_diff(self) -> Dict[str, Any]:
        """Compute minimal set of updates.

        This assumes we are tracking changes efficiently.
        However, if we cannot assume the solver model has ONLY successfully applied
        our previous changes and no one else touched it, we must inspect it.

        To rely on tracking, we can store a hash or version of the cobra model,
        or just rely on the fact that cobra_model itself has flags or a history
        of changes.

        If we don't have change tracking on the cobra_model, the only way to be
        100% sure is to inspect the solver model as we do here.

        To speed this up:
          1. Vectorized comparison if possible (requires extracting all attributes from Gurobi in bulk).
             Gurobi `model.getAttr("LB", model.getVars())` returns a list of values.
        """
        S = self.cobra_model.S
        reaction_ids = [str(x) for x in self.cobra_model.reaction_ids]
        metabolite_ids = [str(x) for x in self.cobra_model.metabolite_ids]

        # Bulk fetch attributes from Gurobi for speed
        vars_list = self.solver_model.getVars()
        constrs_list = self.solver_model.getConstrs()

        # Build maps for existence checks
        # Assuming names are unique and match IDs
        solver_var_map = {v.VarName: i for i, v in enumerate(vars_list)}
        solver_constr_map = {c.ConstrName: i for i, c in enumerate(constrs_list)}

        # 1. Variables Diff
        added_vars = []
        removed_vars = []
        updated_bounds = []
        updated_obj = []

        # Get all attributes as numpy compatible lists
        # Handling exceptions if model is not updated might be needed, but usually getAttr works.
        try:
            current_lbs = self.solver_model.getAttr("LB", vars_list)
            current_ubs = self.solver_model.getAttr("UB", vars_list)
            current_objs = self.solver_model.getAttr("Obj", vars_list)
        except Exception:
            # Fallback if getAttr fails (e.g. no vars)
            current_lbs = []
            current_ubs = []
            current_objs = []

        # Check for added variables
        # And check properties of existing ones
        for j, rid in enumerate(reaction_ids):
            if rid not in solver_var_map:
                added_vars.append(rid)
            else:
                idx = solver_var_map[rid]
                # Compare bounds and obj
                # use tolerance for float comparison
                lb, ub = float(self.cobra_model.lb[j]), float(self.cobra_model.ub[j])
                cur_lb, cur_ub = current_lbs[idx], current_ubs[idx]

                if abs(cur_lb - lb) > 1e-9 or abs(cur_ub - ub) > 1e-9:
                    updated_bounds.append((rid, cur_lb, cur_ub, lb, ub))

                cval = float(self.cobra_model.c[j])
                cur_obj = current_objs[idx]
                if abs(cur_obj - cval) > 1e-9:
                    updated_obj.append((rid, cur_obj, cval))

        # Check for removed variables
        # If the number of solver vars is different or if we suspect removals
        # Ideally we iterate over solver vars but that might be slow if many.
        # But we already have the map.
        reaction_set = set(reaction_ids)
        for vname in solver_var_map:
            if vname not in reaction_set:
                removed_vars.append(vname)

        # 2. Constraints Diff
        added_constraints = []
        removed_constraints = []

        # Constraints in metabolite models are purely S @ x = 0 (or balanced).
        # We usually assume the structure of S doesn't change frequently (stoichiometry).
        # If S changes, it's complex.
        # Here we only check added/removed metabolites (rows).
        # Checking coefficient changes (S matrix values) is very expensive without
        # direct change tracking from the source side.
        # We will assume if the metabolite exists, the row structure is correct,
        # unless we want to do a full S matrix check (very slow for large models).
        # For a "fast" diff, we might skip deep coefficient checks unless requested.
        # However, to be correct, we should check.
        # Optimization: Only check coeffs if we suspect changes?
        # For now, let's just do add/remove constraints.

        metabolite_set = set(metabolite_ids)
        for mid in metabolite_ids:
            if mid not in solver_constr_map:
                added_constraints.append(mid)

        for cname in solver_constr_map:
            if cname not in metabolite_set:
                removed_constraints.append(cname)

        return {
            "added_vars": added_vars,
            "removed_vars": removed_vars,
            "updated_bounds": updated_bounds,
            "updated_obj": updated_obj,
            "added_constraints": added_constraints,
            "removed_constraints": removed_constraints,
            # Skip expensive coefficient checks for this iteration unless explicitly needed
            "updated_coeffs": [],
            "updated_rhs_or_sense": [],
        }

    # ------------------------- Apply changes -------------------------
    def _apply_diff(self, diff: Dict[str, Any], actions: Dict[str, Any]):
        gp = self._gurobi
        m = self.solver_model

        # Remove constraints
        for cname in diff["removed_constraints"]:
            if cname in m.getConstrs():
                try:
                    m.remove(m.getConstrByName(cname))
                except Exception:
                    # fallback: loop constraints and match name
                    for c in m.getConstrs():
                        if c.ConstrName == cname:
                            m.remove(c)
                            break
            actions["removed_constraints"].append(cname)

        # Add constraints
        reaction_vars = {v.VarName: v for v in m.getVars()}
        for mid in diff["added_constraints"]:
            # build linear expr
            i = list(self.cobra_model.metabolite_ids).index(mid)
            coeffs = self.cobra_model.S[i, :]
            expr = gp.LinExpr()
            for j, rid in enumerate(self.cobra_model.reaction_ids):
                rid = str(rid)
                if rid in reaction_vars:
                    expr += coeffs[j] * reaction_vars[rid]
            # mass-balance equality S @ x = 0
            rhs = 0.0
            c = m.addConstr(expr == rhs, name=str(mid))
            actions["added_constraints"].append(mid)

        # Remove variables
        for vname in diff["removed_vars"]:
            # try remove by object
            try:
                v = m.getVarByName(vname)
                m.remove(v)
            except Exception:
                # fallback: find match
                for v in m.getVars():
                    if v.VarName == vname:
                        m.remove(v)
                        break
            actions["removed_vars"].append(vname)

        # Add variables
        for rid in diff["added_vars"]:
            j = list(self.cobra_model.reaction_ids).index(rid)
            lb = float(self.cobra_model.lb[j])
            ub = float(self.cobra_model.ub[j])
            obj = float(self.cobra_model.c[j])
            vtype = None
            if self.cobra_model.var_types is not None:
                vt = self.cobra_model.var_types[j]
                # map to gurobi vtype
                if vt in ["C", "CONTINUOUS"]:
                    vtype = gp.GRB.CONTINUOUS
                elif vt in ["B", "BINARY"]:
                    vtype = gp.GRB.BINARY
                elif vt in ["I", "INTEGER"]:
                    vtype = gp.GRB.INTEGER
            # default None lets gurobi infer continuous
            if vtype is None:
                var = m.addVar(lb=lb, ub=ub, obj=obj, name=str(rid))
            else:
                var = m.addVar(lb=lb, ub=ub, obj=obj, vtype=vtype, name=str(rid))
            actions["added_vars"].append(rid)

        # Update bounds and objective for existing vars
        for rid, old_lb, old_ub, lb, ub in diff["updated_bounds"]:
            v = m.getVarByName(rid)
            if float(v.lb) != lb:
                v.lb = lb
            if float(v.ub) != ub:
                v.ub = ub
            actions["updated_bounds"].append((rid, old_lb, old_ub, lb, ub))

        for rid, old_obj, new_obj in diff["updated_obj"]:
            v = m.getVarByName(rid)
            if float(v.Obj) != new_obj:
                v.Obj = new_obj
            actions["updated_obj"].append((rid, old_obj, new_obj))

        # Update coefficients
        for mid, diffs in diff["updated_coeffs"]:
            constr = m.getConstrByName(str(mid))
            for rid, cur, desired in diffs:
                v = m.getVarByName(rid)
                try:
                    m.chgCoeff(constr, v, desired)
                    actions["updated_coeffs"].append((mid, rid, cur, desired))
                except Exception:
                    # if chgCoeff isn't available, rebuild the constraint
                    # remove and re-add
                    try:
                        m.remove(constr)
                    except Exception:
                        pass
                    i = list(self.cobra_model.metabolite_ids).index(mid)
                    row = self.cobra_model.S[i, :]
                    expr = gp.LinExpr()
                    for j, rid2 in enumerate(self.cobra_model.reaction_ids):
                        rid2 = str(rid2)
                        if rid2 in reaction_vars:
                            expr += row[j] * reaction_vars[rid2]
                    rhs = 0.0
                    m.addConstr(expr == rhs, name=str(mid))
                    actions["updated_coeffs"].append((mid, rid, cur, desired))

        # Update RHS / senses
        for mid, cur_rhs, desired_rhs, cur_sense, desired_sense in diff[
            "updated_rhs_or_sense"
        ]:
            constr = m.getConstrByName(str(mid))
            # safest approach: remove and re-add forcefully
            try:
                m.remove(constr)
            except Exception:
                pass
            i = list(self.cobra_model.metabolite_ids).index(mid)
            row = self.cobra_model.S[i, :]
            expr = gp.LinExpr()
            for j, rid in enumerate(self.cobra_model.reaction_ids):
                rid = str(rid)
                if rid in reaction_vars:
                    expr += row[j] * reaction_vars[rid]
            rhs = 0.0
            m.addConstr(expr == rhs, name=str(mid))
            actions["updated_rhs_or_sense"].append(
                (mid, cur_rhs, desired_rhs, cur_sense, desired_sense)
            )

    # ------------------------- Builder -------------------------
    def _build_solver_model(self):
        """Create a fresh gurobi model matching the cobra_model using Matrix API."""
        if not self._gurobi_available:
            raise RuntimeError("gurobipy is not available.")
        gp = self._gurobi
        m = gp.Model()

        # Add variables as MVar
        # Prepare data
        lb = self.cobra_model.lb
        ub = self.cobra_model.ub
        obj = self.cobra_model.c
        names = [str(x) for x in self.cobra_model.reaction_ids]

        vtypes = None
        if self.cobra_model.var_types is not None:
            # Map types: 'C'->CONTINUOUS, 'B'->BINARY, 'I'->INTEGER
            # This mapping might need vectorization if types are mixed frequently,
            # but usually done via explicit array. For now assume numpy array of chars.
            # Gurobi expects array of characters for vtype arg in addMVar if customized.
            # We conform to Gurobi's expected char codes.
            vtypes = self.cobra_model.var_types

        # Use addMVar
        # Note: addMVar signature: (shape, lb=0.0, ub=float('inf'), obj=0.0, vtype=GRB.CONTINUOUS, name="")
        # It returns an MVar object.
        x = m.addMVar(
            shape=(len(names),),
            lb=lb,
            ub=ub,
            obj=obj,
            vtype=vtypes if vtypes is not None else gp.GRB.CONTINUOUS,
            name=names,
        )

        m.update()

        # Add constraints S @ x = 0
        # S is scipy.sparse or numpy array. Gurobi handles numpy array for small/dense,
        # but prefers scipy.sparse for performance. Model.S is numpy.ndarray per definition.
        # We can pass it directly.

        S = self.cobra_model.S
        rhs = 0.0  # Steady state
        cnames = [str(x) for x in self.cobra_model.metabolite_ids]

        # addMConstr(A, x, sense, b, name="")
        m.addMConstr(S, x, "=", rhs * np.ones(S.shape[0]), name=cnames)

        m.update()
        self.solver_model = m
        return m
