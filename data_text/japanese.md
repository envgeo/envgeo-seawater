EnvGeo-Seawaterは、海水の安定同位体と水文データを対話的に探索するWebアプリです。現在の中核は、2,000点以上からなる **EnvGeo Dataset [ECS–Japan Sea]** です。主要出典はKodama et al. (2024)です。塩分、水温、δ¹⁸O、δD、採取時期、位置を、地図、3D/4D表示、関係図、深度プロファイルで確認できます。

EnvGeo Datasetは、京都大学石村研究室の石村豊穂が統一した分析手順に基づいて測定した海水安定同位体データを中核とするデータセットです。分析にはPicarro L2130-iを使用し、茨城工業高等専門学校および京都大学で行いました。水文項目や別の参照データセットの出典は **Data Sources** を確認してください。

日本周辺の参照データや、NASA GISS Global Seawater Oxygen Isotope Database、PAGES CoralHydro2kなどを収録しています。同梱データの絞り込み前の件数は、**EnvGeoが2,222件**、**EnvGeo + Around Japanが4,245件**、**EnvGeo + Globalが63,931件**です。各件数には、より狭い範囲の選択に含まれる観測も含みます。

Wakitaの津軽海峡船舶観測**1,604件**をAround JapanとGlobalに、CISE-LOCEAN V6の**15,566件**をGlobalに収録しています。 [Wakita et al. (2023)、JAMSTEC、DOI 10.17596/0002745](https://doi.org/10.17596/0002745)・[waterisotopes-CISE-LOCEAN (2026)、SEANOE、DOI 10.17882/71186](https://doi.org/10.17882/71186)

Globalでは、CoralHydro2kに収録された旧版のCISE-LOCEANと照合した27組に限り、V6の記録を優先します。Data Overlap Checkでは両出典の元記録を確認できます。原試料IDでの同一性は未確認です。

また、ユーザーデータのアップロードとプロット機能も備えています。

## 主な機能

- **EnvGeo Dataset：** 観測地点や採取時期を絞り込んで中核データセットを探索できます。
- **比較用データセット：** 同梱の地域・全球データを同じ条件で絞り込み、出典ごとに比較できます。
- **可視化：** サイドバーから、地図、2D/3D/4D表示、T–S図、深度プロファイルなどのページを開けます。
- **ブラウザからのアップロード：** **User Data Check Quick Visualizer** では、CSV/XLSXファイルを現在のブラウザセッション内で確認・可視化できます。2Dplus、3D/4D、salinity–d18O、mapping、T–S、custom-parameter、depth-profile、vertical-sectionの各ページでも、アップロードデータを利用できます。

## はじめに・日本語マニュアル

1. サイドバーからページを選び、同梱された海水同位体・水文データを探索します。
2. CSV/XLSXを確認する場合は、まず **User Data Check Quick Visualizer** を開き、欠損値や品質情報を確認して簡単な2D–4D図を作成します。
3. 対応するページでは、**Data filtering** で参照データセットを選び、条件を変えた後に **Apply settings** を選ぶと図が更新されます。

Homeの **Manual** タブには簡潔な使い方を、[オンライン日本語利用ガイド](https://envgeo.github.io/seawater_map/index_Japanese.html)にはページごとの説明を掲載しています。

## データと引用

EnvGeo-Seawaterは可視化・比較のためのツールです。結果を利用する際は、**Data Sources** と **Filtered dataset** に示される元データの出典を引用してください。研究室で分析した追加データセットは、公表と来歴記録が整った後にのみ追加します。

ダウンロード機能があるページでは、図を研究・教育目的で書き出せます。本アプリケーションの引用方法は、リポジトリのREADMEおよびRelease資料を参照してください。

[研究室Webサイト](https://envgeo.h.kyoto-u.ac.jp/sw_jpn/)

開発・公開：石村豊穂（京都大学）。PythonとStreamlitを用いて開発しました。

**AI支援による開発について:** バージョン1.3以降、コードレビュー、実装草案の作成、リファクタリング、テスト設計、バグ調査、文書整備にOpenAI CodexとAnthropic Claude Codeを活用しています。AIツールを著者または共同開発者として位置付けていません。科学的・設計上の判断、最終レビュー、検証、公開内容の責任は人間の著者が負います。
