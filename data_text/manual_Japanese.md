# はじめに

サイドバーからページを選び、同梱した海水同位体・水文データを探索します。対話的な図と操作項目を十分に表示するため、デスクトップまたはノートPCのブラウザを推奨します。スマートフォンやタブレットでは表示領域が限られる場合があります。

サイドバーではデータの選択、アップロード、列対応、アップロード点のマーカー設定、フィルタリングを行います。図や地図の見た目など、ページごとの設定はメイン画面の図や地図の近くで操作します。設定項目はページによって異なります。

EnvGeo Datasetは、京都大学石村研究室の石村豊穂が統一した分析手順に基づいて測定した海水安定同位体データを中核とします。分析にはPicarro L2130-iを使用し、茨城工業高等専門学校および京都大学で行いました。水文項目や別の参照データセットにはそれぞれ出典があり、**Data Sources** で確認できます。

## 最初の操作例

1. **User Data Check Quick Visualizer** の **Uploaded data overlay** からCSV、XLSX、XLSファイルをアップロードします。列対応を確認し、**Data filtering** でアップロードデータを選んでフィルターを適用します。欠損値や品質フラグを確認し、簡単な2D–4D図を作成します。
2. 対応する専門ページでは、**Data filtering** で同梱参照データと、必要に応じて **Uploaded data** を選びます。条件を変更した後、**Apply settings** を選ぶと図が更新されます。
3. 専門ページでは、同梱参照データまたは任意のローカル **User Excel data** を使います。空間分布の概観には **2Dplus Visualizer**、経度・緯度・深度と変数の関係には **3D 4D Visualizer**、より詳しい水文・同位体の確認にはsalinity–d18O、mapping、T–S、depth-profileの各ページを使います。**Data Overlap Check** ではアップロードデータと同梱データの重複候補を確認できます。

## ユーザーデータ

`local_data/user_data.xlsx` は、常時読み込む **User Excel data** ワークフローのための、値を含まない公開サンプルです。repositoryの外にある研究者自身のCSV、XLSX、XLSデータを使う場合は、アプリ起動前に `ENVGEO_LOCAL_USER_DATA_PATH` を設定します。ブラウザからアップロードしたファイルは現在のセッションだけで使用され、同梱参照データセットには書き込まれません。ブラウザアップロードは **User Data Check Quick Visualizer**、Interactive 2Dplus・3D/4D、およびsalinity–d18O、mapping、T–S、custom-parameter、depth-profile、vertical-sectionの各ページで使えます。**Data Overlap Check** でも、アップロードデータを同梱データと比較できます。

## ページの状態と解釈上の注意

**Vertical Section Visualizer** では補間による断面図を作成します。補間結果を解析結果として扱う前に、観測点とデータ分布を必ず確認してください。**Correlation Overview** は、探索・開発時のワークフローを保存したアーカイブページであり、新機能の追加対象ではありません。

参照データの出典、引用方法、既知の制約は、Homeの **Data Sources**、**About**、**Updates** タブ、およびrepositoryの文書で確認できます。
