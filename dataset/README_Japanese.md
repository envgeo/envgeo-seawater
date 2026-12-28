# データセットの版管理

[English](README.md)

## Around Japan

**EnvGeo + Around Japan** と **EnvGeo + Global** は同じ現行の地域ブックを読み込みます。データの版番号はアプリの版番号と独立しています。

| データ版 | ブック | 観測行数 | 収録内容・変更 |
| --- | --- | ---: | --- |
| **v02** · 2026-12-28 | [11_AROUND_JAPAN_PUB_20261228.xlsx](11_AROUND_JAPAN_PUB_20261228.xlsx) | 483 | v01の419行を引き継ぎ、窪田ほか（2022）の沿岸観測64行を追加。原典の地点ID、沿岸採水注記、短縮引用、完全な書誌情報を保持。 |
| v01 · 2026-03-05 | `11_AROUND_JAPAN_PUB_20260305.xlsx` | 419 | Yamamoto、Sakamoto、Kodaira、Horikawaの地域観測を収録。ローカルの `old/` に保管。 |

v02の追加出典は[窪田ほか（2022）の表1](https://doi.org/10.2343/geochemj.GJ22021)です。

## Around Japanの更新

1. 新版のファイル名は `11_AROUND_JAPAN_PUB_vNN_YYYYMMDD.xlsx` とします。検証済みのv01・v02のファイル名は維持し、新版の日付、出典、変更、行数を上の表に追記します。
2. 共通のデータ一覧と配布対象ファイルの一覧を更新します。通常の読み込みとData Overlap Checkで件数、原典ID、重複候補を確認します。
3. 統合に使う元ファイルは `original/`、旧版ブックは `old/` に保管します。両フォルダはローカル専用で、Git・ソース配布物・wheelから除外します。
