# 概要

## このアプリでできること

EnvGeo-Seawaterは、海水の安定同位体・水文データを探索するためのインタラクティブなWebアプリです。

地図、水温–塩分図、塩分–δ¹⁸O関係図、深度プロファイル、2D/3D/4D可視化に対応しています。

**EnvGeo Dataset [ECS–Japan Sea]**（Kodama et al., 2024）を中核とし、NASA GISSとPAGES CoralHydro2kを含む地域・全球参照データを収録しています。同梱データの絞り込み前の件数は、**EnvGeoが2,222件**、**EnvGeo + Around Japanが4,245件**、**EnvGeo + Globalが63,931件**です。各件数には、より狭い範囲の選択に含まれる観測も含みます。

Wakitaの津軽海峡船舶観測**1,604件**をAround JapanとGlobalに、CISE-LOCEAN V6の**15,566件**をGlobalに収録しています。 [Wakita et al. (2023)、JAMSTEC、DOI 10.17596/0002745](https://doi.org/10.17596/0002745)・[waterisotopes-CISE-LOCEAN (2026)、SEANOE、DOI 10.17882/71186](https://doi.org/10.17882/71186)

Globalでは、CoralHydro2kに収録された旧版のCISE-LOCEANと照合した27組に限り、V6の記録を優先します。Data Overlap Checkでは両出典の元記録を確認できます。原試料IDでの同一性は未確認です。

結果を利用する際は、**Data Sources** と **Filtered dataset** に示される元データの出典を引用してください。

EnvGeo Datasetは、京都大学石村研究室の石村豊穂が統一した分析手順に基づいて測定した海水安定同位体データを中核とするデータセットです。分析にはPicarro L2130-iを使用し、茨城工業高等専門学校および京都大学で行いました。水文項目や別の参照データセットには、それぞれの出典があります。

## 想定ユーザー

- 海洋地球化学の研究者
- 海洋学を学ぶ学生
- 自分の海水データを参照データセットと比較したいユーザー

## ローカル導入

標準インストールには、Matplotlibの図に日本語を表示するための
`japanize-matplotlib`を含めています。ソースから実行する場合は、このパッケージがなくても、
対応するローカルの日本語フォントを代わりに使えます。どちらもなくてもアプリは動作しますが、
静的な図の日本語が正しく表示されない場合があります。

公開パッケージは、ソースリポジトリをcloneせずに、次のようにローカルアプリを導入・起動できます。

```bash
python -m pip install envgeo-seawater
envgeo-seawater
```

**Python 3.12を推奨** します。Python 3.13は、どのプラットフォームでも条件付きサポートです。固定しているNumPyまたはPyProjに対応する完成済みパッケージ（wheel）が利用できない場合、pipはソースからビルドを試みます。このビルドには数分かかることがあり、ネイティブのビルド環境が必要です。この条件はM1 Mac固有でも、Cartopy固有でもありません。macOSでPython 3.13を使う場合は、AppleのCommand Line Toolsを導入してから再試行してください。導入に失敗した場合は、[安定版README](https://github.com/envgeo/seawater_map/blob/main/README_Japanese.md)にあるPython 3.12のConda fallbackを使ってください。Python 3.14は、v1.3.5とv1.3.6のどちらも、固定している依存関係では未対応です。Python 3.12を使用してください。

## ローカル利用とオンライン機能

ローカル導入後は、同梱データの読み込み、フィルタリング、解析、図版生成を、ホストされたEnvGeo-SeawaterのWebサービスに依存せずに実行できます。安定したローカルの作業環境が必要な場面で有用です。ただし、オンライン背景地図タイル、外部の文書・出典リンクにはネットワーク接続が必要です。接続できない場合は、利用できるページではオフライン地図を選択してください。

## 設定する場所

サイドバーでは、データセットの選択、ファイルのアップロードと列対応、アップロード点のマーカー設定、データの絞り込みを行います。データを選んだ後のページ固有の設定は、メイン画面で操作します。例えば、図の近くの **Figure controls** で図の見た目を、地図の近くの **Map controls** で地図の表示を、**Section controls** で断面の選択を調整します。利用できる設定や配置はページによって異なります。

## 基本的な流れ

1. サイドバーからページを選びます。一時的なファイルを使う場合は、**User Data Check & Quick Visualizer** でCSV/XLSXをアップロードします。ファイルは現在のブラウザセッション内だけで扱われます。
2. 常時使うローカル表を読み込む場合は、アプリ起動前に`ENVGEO_LOCAL_USER_DATA_PATH`で、repository外のCSV、XLSX、XLSファイルを指定します。同梱の`local_data/user_data.xlsx`はゼロ値の公開サンプルです。個人データをrepositoryやアプリフォルダへ入れないでください。
3. **Data filtering** で参照データセットを選び、条件を調整します。常時読み込み表を設定した場合は`User Excel data`、セッション内アップロードが使える場合は`Uploaded data`が表示されます。
4. 条件を変更した後に **Apply settings** を選び、必要に応じて図の設定を調整します。
5. 地図、図、表、品質フラグを確認する。
6. ページに操作がある場合は、必要に応じて図や抽出データの概要をダウンロードします。

### 観測時期を変えて図を見比べる

1. [水平コンター（Mapping）](32_isotope_hydrographic_mapping.md)または[鉛直断面（Vertical Section）](53_vertical_section.md)を開きます。水平コンターなら海域と水深、鉛直断面なら測線と片側幅をそろえます。**Data filtering** で **Year** または **Month** を変更し、**Apply settings** を押します。
2. 水平コンターでは観測点を重ねるか、**Scatter Map** で観測点だけを表示します。鉛直断面では、断面上の観測点と **Section Overview Map** の位置を見比べます。時期ごとに観測が集中する場所や、点と点の間を広く補間している場所を確認します。
3. 比べたい図を、[水平コンター](32_isotope_hydrographic_mapping.md#contour-zip)または[鉛直断面](53_vertical_section.md#contour-zip)の手順に沿って、それぞれZIPで保存します。後から `settings.json` で絞り込みや描画条件を、`observations.csv` と `interpolation_inputs.csv` で補間に使った観測を確認できます。格子値や空白の理由は `grid.csv` に入っています。

## 主なデータ項目

- δ¹⁸O（`d18O`）
- δD（`dD`）
- d-excess
- 塩分
- 水温
- 水深
- 緯度・経度
- 採水年・月

## 注意点

- beta と表示されたページは、ワークフローや科学的な扱いを調整中です。
- 全球データを大きく選択すると、3D/4D表示が重くなることがあります。
- ブラウザからアップロードしたデータは、現在のStreamlitセッションのメモリ内だけで扱い、アプリは保存しません。アップロードは **User Data Check & Quick Visualizer** に加え、salinity–d18O、mapping、T–S、custom-parameter、depth-profile、vertical-section、2Dplus、3D/4Dの各ページで使えます。
- `User Excel data`は、repository外のパスから読み込む常時データセットです。セッション限定の`Uploaded data`とは別に扱います。
- Vertical Sectionの補間結果は慎重な解釈が必要です。解析結果として扱う前に、観測点、設定、データ密度を確認してください。
- Correlation Overviewは、バージョン1.2までの全作業を手作業で開発した探索的ワークフローのアーカイブです。必要最小限の互換性維持を行います。
