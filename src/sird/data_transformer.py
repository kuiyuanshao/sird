import pandas as pd
import torch
from sklearn.preprocessing import OneHotEncoder
import numpy as np

class DataTransformer:
    def __init__(self, data_info, config):
        self.data_info = data_info
        self.config = config
        self.df_raw = None
        self.df_transformed = None

        self.mins = {}
        self.num_models = {}
        self.cat_encoders = {}
        self.Q_matrices = {}

        self.generated_columns = None

        processing_cfg = self.config.get("processing", {})
        self.log = processing_cfg.get('log', True)
        self.drop_constant_conditions = processing_cfg.get("drop_constant_conditions", False)
        self.dropped_constant_conditions = ()
        self.valid_mask = None
        self.discrete = self.config.get("diffusion", {}).get("discrete", "Multinomial")

    @staticmethod
    def _phase_two_validation_mask(raw, data_info):
        target = next((v for v in data_info.get("phase2_vars", []) if "_mode" not in v), None)
        if target in raw:
            return raw[target].notna().to_numpy()
        return np.ones(len(raw), dtype=bool)

    def _identify_constant_conditions(self, df):
        if not self.drop_constant_conditions or not (self.valid_mask.any() and (~self.valid_mask).any()):
            return ()
        excluded = set(self.data_info.get("phase1_vars", [])) | set(self.data_info.get("phase2_vars", []))
        aux_cols = [
            col for col in list(self.data_info.get("num_vars", [])) + list(self.data_info.get("cat_vars", []))
            if col in df.columns and col not in excluded
        ]
        if not aux_cols:
            return ()
        raw_aux = df[aux_cols]
        validated_unique = raw_aux.loc[self.valid_mask].nunique(dropna=False)
        unvalidated_unique = raw_aux.loc[~self.valid_mask].nunique(dropna=False)
        constant_in_both = validated_unique.eq(1) & unvalidated_unique.eq(1)
        return tuple(constant_in_both[constant_in_both].index)

    def fit(self, df):
        self.valid_mask = self._phase_two_validation_mask(df, self.data_info)
        self.dropped_constant_conditions = self._identify_constant_conditions(df)
        self.df_raw = df.copy()
        self._clean_categorical_strings(self.df_raw)
        self.df_transformed = self.df_raw.copy()

        self.mins.clear()
        if self.log:
            self._fit_apply_log()
        self._fit_numeric()
        self._fit_categorical()

        return self

    def transform(self):
        target_df = self.df_transformed
        numeric_part = self._transform_numeric(target_df)
        categorical_part = self._transform_categorical(target_df)

        combined_data = {**numeric_part, **categorical_part}
        out_df = pd.DataFrame(combined_data, index=target_df.index)
        self.generated_columns = out_df.columns.tolist()
        return out_df

    def inverse_transform(self, df):
        out_df = df.copy()
        out_df = self._inverse_categorical(out_df)
        out_df = self._inverse_numeric(out_df)
        if self.mins:
            out_df = self._inverse_log(out_df)

        return out_df

    def _clean_categorical_strings(self, df):
        for col in self.data_info['cat_vars']:
            if col in df.columns:
                def clean_val(x):
                    s = str(x).strip()
                    if s.endswith('.0') and s[:-2].isdigit():
                        return s[:-2]
                    return s

                df[col] = df[col].apply(clean_val)

    def _fit_apply_log(self):
        p1_vars = self.data_info.get('phase1_vars', [])
        p2_vars = self.data_info.get('phase2_vars', [])
        processed_numerics = set()

        for p1, p2 in zip(p1_vars, p2_vars):
            if p1 in self.data_info[
                'num_vars'] and p1 in self.df_transformed.columns and p2 in self.df_transformed.columns:
                v1 = pd.to_numeric(self.df_transformed[p1], errors='coerce')
                v2 = pd.to_numeric(self.df_transformed[p2], errors='coerce')
                combined_min = min(v1.min(), v2.min())
                shift = abs(combined_min) + 1.0 if combined_min <= 0 else 0.0

                self.mins[p1] = shift
                self.mins[p2] = shift
                vals1 = np.log1p(v1 + shift)
                vals2 = np.log1p(v2 + shift)
                self.df_transformed[p1] = vals1
                self.df_transformed[p2] = vals2
                processed_numerics.update([p1, p2])

        for col in self.data_info['num_vars']:
            if col in self.dropped_constant_conditions:
                continue
            if col not in processed_numerics and col in self.df_transformed.columns:
                vals = pd.to_numeric(self.df_transformed[col], errors='coerce')
                shift = vals.min()
                shift = abs(shift) + 1.0 if shift <= 0 else 0.0
                self.mins[col] = shift
                self.df_transformed[col] = np.log1p(vals + shift)


    def _inverse_log(self, df):
        for col, shift in self.mins.items():
            if col in df.columns:
                df[col] = np.expm1(df[col]) - shift
        return df

    def _fit_numeric(self):
        for col in self.data_info['num_vars']:
            if col in self.dropped_constant_conditions:
                continue
            if col in self.df_transformed.columns:
                data = self.df_transformed[col].dropna().values
                self.num_models[col] = {
                    'mean': float(np.mean(data)), 'std': float(np.std(data))
                }

    def _transform_numeric(self, df):
        collected = {}
        for col, model in self.num_models.items():
            if col not in df.columns:
                continue
            vals = pd.to_numeric(df[col], errors='coerce').values.astype(np.float32)
            mask = ~np.isnan(vals)
            standardised = np.zeros(vals.shape, dtype=np.float32)
            standardised[mask] = (vals[mask] - model['mean']) / (model['std'] + 1e-6)
            collected[col] = standardised
        return collected

    def _inverse_numeric(self, df):
        for col, model in self.num_models.items():
            if col in df.columns:
                df[col] = df[col] * (model['std'] + 1e-6) + model['mean']
        return df

    def _fit_categorical(self):
        p1_vars = self.data_info.get('phase1_vars', [])
        p2_vars = self.data_info.get('phase2_vars', [])
        is_bits = self.discrete == 'AnalogBits'

        pair_unions = {}
        for p1, p2 in zip(p1_vars, p2_vars):
            if p1 in self.df_transformed.columns and p2 in self.df_transformed.columns:
                v1 = self.df_transformed[p1].dropna().astype(str)
                v1 = v1[~v1.isin(["nan", "None", "NaN"])]
                v2 = self.df_transformed[p2].dropna().astype(str)
                v2 = v2[~v2.isin(["nan", "None", "NaN"])]
                pair_unions[p1] = np.union1d(v1.unique(), v2.unique())
                pair_unions[p2] = pair_unions[p1]

        for col in self.data_info['cat_vars']:
            if col in self.dropped_constant_conditions or col not in self.df_transformed.columns:
                continue
            series = self.df_transformed[col].dropna().astype(str)
            series_valid = series[~series.isin(["nan", "None", "NaN"])]
            original_cats = series_valid.unique()
            fallback_cat = series_valid.mode()[0] if not series_valid.empty else "Missing"

            cats = pair_unions.get(col, original_cats)

            if is_bits:
                num_classes = len(cats)
                num_bits = max(1, int(np.ceil(np.log2(num_classes))))

                self.cat_encoders[col] = {
                    'type': 'bits',
                    'num_bits': num_bits,
                    'cat_to_int': {c: i for i, c in enumerate(cats)},
                    'int_to_cat': {i: c for i, c in enumerate(cats)},
                    'union_categories': cats,
                    'original_categories': set(original_cats),
                    'fallback': fallback_cat
                }
            else:
                enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                enc.fit(cats.reshape(-1, 1))
                self.cat_encoders[col] = {
                    'type': 'onehot',
                    'encoder': enc,
                    'union_categories': cats,
                    'original_categories': set(original_cats),
                    'fallback': fallback_cat
                }

    def _compute_q_matrix(self, p1, p2):
        valid = self.df_transformed[p1].notna() & self.df_transformed[p2].notna()
        d1 = self.df_transformed.loc[valid, p1].astype(str)
        d2 = self.df_transformed.loc[valid, p2].astype(str)

        enc1 = self.cat_encoders[p1]
        enc2 = self.cat_encoders[p2]

        if enc1['type'] == 'onehot':
            idx1 = enc1['encoder'].transform(d1.values.reshape(-1, 1)).argmax(axis=1)
            idx2 = enc2['encoder'].transform(d2.values.reshape(-1, 1)).argmax(axis=1)
        elif enc1['type'] == 'bits':
            idx1 = np.array([enc1['cat_to_int'].get(val, 0) for val in d1])
            idx2 = np.array([enc2['cat_to_int'].get(val, 0) for val in d2])
        K1, K2 = len(enc1['union_categories']), len(enc2['union_categories'])

        Q = np.zeros((K1, K2))
        np.add.at(Q, (idx1, idx2), 1)
        self.Q_matrices[p2] = torch.tensor((Q + 1) / (Q + 1).sum(axis=1, keepdims=True), dtype=torch.float32)

    def _transform_categorical(self, df):
        collected = {}
        for col, enc in self.cat_encoders.items():
            if col not in df.columns: continue
            mask = df[col].notna().values
            series_filled = df[col].fillna(enc['fallback']).astype(str)
            if enc['type'] == 'onehot':
                encoded = enc['encoder'].transform(series_filled.values.reshape(-1, 1))
                encoded[~mask] = 0.0
                for i, c in enumerate(enc['union_categories']):
                    collected[f"{col}_{c}"] = encoded[:, i].astype(np.float32)

            elif enc['type'] == 'bits':
                num_bits = enc['num_bits']
                int_vals = np.array([enc['cat_to_int'].get(val, 0) for val in series_filled])
                for b in range(num_bits - 1, -1, -1):
                    bit_col = ((int_vals >> b) & 1).astype(np.float32) * 2.0 - 1.0
                    collected[f"{col}_bit_{num_bits - 1 - b}"] = bit_col

        return collected

    def _inverse_categorical(self, df):
        for col, enc in self.cat_encoders.items():
            if enc['type'] == 'onehot':
                cats = enc['union_categories']
                col_names = [f"{col}_{c}" for c in cats]
                present = [c for c in col_names if c in df.columns]
                if not present: continue

                indices = np.argmax(df[present].values, axis=1)
                raw_decoded = cats[indices]
                df[col] = [
                    val if val in enc['original_categories'] else enc['fallback']
                    for val in raw_decoded
                ]
                df.drop(columns=present, inplace=True)

            elif enc['type'] == 'bits':
                num_bits = enc['num_bits']
                col_names = [f"{col}_bit_{b}" for b in range(num_bits)]
                present = [c for c in col_names if c in df.columns]
                if len(present) != num_bits: continue
                bit_vals = df[present].values > 0.0
                powers_of_two = 2 ** np.arange(num_bits - 1, -1, -1)
                reconstructed_ints = (bit_vals * powers_of_two).sum(axis=1)
                def map_back(val):
                    decoded_cat = enc['int_to_cat'].get(int(val), None)
                    if decoded_cat is None or decoded_cat not in enc['original_categories']:
                        return enc['fallback']
                    return decoded_cat
                df[col] = [map_back(v) for v in reconstructed_ints]
                df.drop(columns=present, inplace=True)

        return df

    def get_sird_schema(self):
        if self.generated_columns is None: raise RuntimeError("Run transform first.")
        schema = []
        df_cols = self.generated_columns
        p1_vars = self.data_info.get('phase1_vars', [])
        p2_vars = self.data_info.get('phase2_vars', [])

        def get_type_pair(name):
            if name in p1_vars: return 'p1', p2_vars[p1_vars.index(name)]
            if name in p2_vars: return 'p2', p1_vars[p2_vars.index(name)]
            return 'aux', None

        for col in self.data_info['num_vars']:
            if col in df_cols:
                idx = df_cols.index(col)
                v_role, pair = get_type_pair(col)
                schema.append({'name': col, 'type': f'numeric_{v_role}', 'num_classes': 1,
                               'start_idx': idx, 'end_idx': idx + 1, 'pair_partner': pair})

        for col in self.data_info['cat_vars']:
            enc = self.cat_encoders.get(col)
            if not enc: continue

            if enc['type'] == 'onehot':
                cats = enc['union_categories']
                idxs = sorted([df_cols.index(f"{col}_{c}") for c in cats if f"{col}_{c}" in df_cols])
            elif enc['type'] == 'bits':
                num_bits = enc['num_bits']
                idxs = sorted([df_cols.index(f"{col}_bit_{b}") for b in range(num_bits) if f"{col}_bit_{b}" in df_cols])

            if idxs:
                v_role, pair = get_type_pair(col)
                schema.append({'name': col, 'type': f'categorical_{v_role}',
                               'num_classes': len(idxs), 'start_idx': idxs[0], 'end_idx': idxs[-1] + 1,
                               'pair_partner': pair})
        return schema
