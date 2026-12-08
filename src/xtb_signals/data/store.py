"""Almacén de velas en Parquet: <root>/asset=<A>/timeframe=<TF>/year=<YYYY>.parquet.

``root`` puede ser una ruta local o ``s3://bucket/prefijo`` (requiere el extra ``s3``).
Cada escritura fusiona con lo existente y elimina duplicados por ``ts``: la
descarga incremental es idempotente.
"""
from __future__ import annotations

import pandas as pd

from .providers.base import BAR_COLUMNS, empty_bars


class ParquetStore:
    def __init__(self, root: str):
        self.root = root.rstrip("/")
        self.is_s3 = self.root.startswith("s3://")
        if not self.is_s3:
            import os
            os.makedirs(self.root, exist_ok=True)

    def _path(self, asset: str, timeframe: str, year: int) -> str:
        return f"{self.root}/asset={asset}/timeframe={timeframe}/year={year}.parquet"

    def _exists(self, path: str) -> bool:
        if self.is_s3:
            import fsspec
            return fsspec.filesystem("s3").exists(path)
        import os
        return os.path.exists(path)

    def _mkdirs(self, path: str) -> None:
        if not self.is_s3:
            import os
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def write(self, asset: str, timeframe: str, bars: pd.DataFrame) -> int:
        if bars.empty:
            return 0
        written = 0
        for year, chunk in bars.groupby(bars.index.year):
            path = self._path(asset, timeframe, int(year))
            if self._exists(path):
                chunk = pd.concat([pd.read_parquet(path), chunk])
            chunk = chunk[~chunk.index.duplicated(keep="last")].sort_index()
            self._mkdirs(path)
            chunk[BAR_COLUMNS].to_parquet(path)
            written += len(chunk)
        return written

    def read(self, asset: str, timeframe: str, start=None, end=None) -> pd.DataFrame:
        years = self.years(asset, timeframe)
        if not years:
            return empty_bars()
        df = pd.concat([pd.read_parquet(self._path(asset, timeframe, y)) for y in years]).sort_index()
        return df.loc[start:end]

    def years(self, asset: str, timeframe: str) -> list[int]:
        base = f"{self.root}/asset={asset}/timeframe={timeframe}"
        if self.is_s3:
            import fsspec
            fs = fsspec.filesystem("s3")
            names = fs.ls(base) if fs.exists(base) else []
        else:
            import os
            names = os.listdir(base) if os.path.isdir(base) else []
        return sorted(int(n.rsplit("year=", 1)[1].split(".")[0]) for n in names if "year=" in n)

    def last_timestamp(self, asset: str, timeframe: str) -> pd.Timestamp | None:
        years = self.years(asset, timeframe)
        if not years:
            return None
        df = pd.read_parquet(self._path(asset, timeframe, years[-1]))
        return df.index.max() if not df.empty else None
