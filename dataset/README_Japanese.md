# データセットの版管理

[English](README.md)

## Around Japan

**EnvGeo + Around Japan** と **EnvGeo + Global** は同じ現行の地域ブックを読み込みます。データの版番号はアプリの版番号と独立しています。

| データ版 | ブック | 観測行数 | 収録内容・変更 |
| --- | --- | ---: | --- |
| **v03** · 2026-12-29 | [11_AROUND_JAPAN_PUB_v03_20261229.xlsx](11_AROUND_JAPAN_PUB_v03_20261229.xlsx) | 419 | 現行の地域ブック。初版v01と同一内容に戻した。 |
| v02 · 2026-12-28 | `11_AROUND_JAPAN_PUB_20261228.xlsx` | 483 | 初版419行に窪田ほか（2022）の沿岸観測64行を試験統合。ローカルの `old/` に保管。 |
| v01 · 2026-03-05 | `11_AROUND_JAPAN_PUB_20260305.xlsx` | 419 | Yamamoto、Sakamoto、Kodaira、Horikawaの地域観測を収録。ローカルの `old/` に保管。 |

v02の追加出典は[窪田ほか（2022）の表1](https://doi.org/10.2343/geochemj.GJ22021)です。

### Wakitaの船舶観測

[12_Wakita_Tsugaru_20250404.csv](12_Wakita_Tsugaru_20250404.csv) はJAMSTEC提供の船舶観測時系列の2025年4月4日更新版に基づき、δ¹⁸Oのある1,604行をAround JapanとGlobalに収録します。絞り込みでは両方とも「Around Japan」に含まれ、「Reference」でWakita et al. (2023)を選べます。経度未確認のUS476／OS1の7行は採否保留です。原本Excelの行番号と原典値・品質フラグを保持し、塩分2行と換算水深3行は該当項目だけを解析で保留します。理由は各行に記録しています。[Wakita et al. (2023), DOI 10.17596/0002745](https://doi.org/10.17596/0002745)

## CISE-LOCEAN V6（Global）

[73_CISE_LOCEAN_V6_133142.csv](73_CISE_LOCEAN_V6_133142.csv) はV6の配布ファイル133142から作成した15,566行です。原典行番号、配布値・補正前の同位体値、原典品質フラグ、EnvGeoの注記を保持します。水深は水圧と観測緯度から換算しています。日付に不整合のある4行は収録保留です。Ovide2016の原典1928行は原典値とフラグを保持し、読み込み時にδ¹⁸Oとd-excessだけを解析から保留します。

[73_CISE_LOCEAN_V6_priority_pairs.csv](73_CISE_LOCEAN_V6_priority_pairs.csv) はGlobalでV6を優先する照合済み27組の対応表です。Data Overlap CheckではCoralHydro2k側の原観測も参照できます。27組は来歴が強く対応しており、原試料IDによる同一性は未確認です。

出典は waterisotopes-CISE-LOCEAN (2026), *Water isotopes of sea water analyzed since 1998 at LOCEAN*, V6, SEANOEです。[データDOI 10.17882/71186](https://doi.org/10.17882/71186) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Reverdin et al. (2022) のデータ解説](https://doi.org/10.5194/essd-14-2721-2022)

## Around Japanの更新

1. 新版のファイル名は `11_AROUND_JAPAN_PUB_vNN_YYYYMMDD.xlsx` とします。検証済みのv01・v02のファイル名は維持し、新版の日付、出典、変更、行数を上の表に追記します。
2. 共通のデータ一覧と配布対象ファイルの一覧を更新します。通常の読み込みとData Overlap Checkで件数、原典ID、重複候補を確認します。
3. 統合に使う元ファイルは `original/`、旧版ブックは `old/` に保管します。両フォルダはローカル専用で、Git・ソース配布物・wheelから除外します。
