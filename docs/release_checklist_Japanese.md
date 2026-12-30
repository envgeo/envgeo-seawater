# EnvGeo-Seawater Release Checklist（日本語版）

[English version](release_checklist.md)

テストサイトの公開、GitHub更新、Release作成、Zenodoでのversion archiveの前に、この確認項目を使います。

このチェックリストは開発・公開前確認に用います。正式なGitHub ReleaseとZenodo archiveは、
安定版`seawater_map` repositoryの確認済みcommitから作成します。

## 1. ローカル環境

### 次回リリース候補（開発版 `1.3.7.dev0`）

- [x] 開発版の収録件数（EnvGeo Dataset 2,222、Around Japan 4,245、Global 63,931）、Wakita 1,604件とCISE-LOCEAN V6 15,566件の収録先、Globalの27組のV6優先を日英の説明案に記録した。[メタデータ案](release_metadata_draft_Japanese.md)
- [x] `caa8ad0` はPython 3.10／Streamlit 1.55.0とPython 3.12／Streamlit 1.63.0でテストとwheel確認が通過。開発用CloudでMappingのコンター、設定JSON・TXTの一致とJSON復元を確認した。[CI #140](https://github.com/envgeo/envgeo-seawater/actions/runs/52699397128)
- [ ] WakitaのGitHub・wheelでの配布範囲を念のため確認し、sdist・Zenodoなど該当する配布先の扱いを記録する。CISE V6のCC BY 4.0帰属表示、版・DOI・変更内容を配布物ごとに確認する。[再配布監査](dataset_redistribution_audit_Japanese.md)
- [ ] 正式版の候補が確定したらclean checkoutからwheel・sdistを作り、CSV3ファイル、引用、日英マニュアルとスクリーンショットの収録、および原本・旧版・内部資料の非同梱を確認する。正式版のCI・Cloud・公開ページで改めて確認する。

### v1.3.6の公開記録

- [x] 確認済みの正式版commit `43607fbe28cb51c32d26c9744b8a59fa38c46511`を、
  [GitHub Release v1.3.6](https://github.com/envgeo/seawater_map/releases/tag/v1.3.6)として公開した。
- [x] 同commitの[GitHub Actions #99](https://github.com/envgeo/seawater_map/actions/runs/50795955446)で、Python 3.10・3.12のテストとwheel確認の両ジョブが成功した。独立環境でのwheel確認を含む。詳細は保守ログを参照。
- [x] 利用者が確認済みのwheelとsdistを[PyPI 1.3.6](https://pypi.org/project/envgeo-seawater/1.3.6/)にアップロードした。以下のSHA-256は、ローカルの公開用ファイル、PyPIからダウンロードしたファイル、PyPIのメタデータで一致した（2026-12-22確認）。
  - `envgeo_seawater-1.3.6-py3-none-any.whl`：`b9b0a6333925e88b4fdc54df618d51d2fcd2d0ff4d77b6a4d0b03ca26905d220`
  - `envgeo_seawater-1.3.6.tar.gz`：`629bb101c7467a142da550a550368aad7296540a871c31a1ab0a70463476fb38`
- [x] Zenodoのv1.3.6記録は2026-12-22に公開された。固定版DOI：<https://doi.org/10.5281/zenodo.25512099>。
- [x] 2026-12-22、GitHub Releaseの公開内容をキャッシュを避けたAPI取得で確認した。日英の引用欄に1.3.6の固定版DOIと全バージョン共通のDOIが記載され、固定版DOIを未確定とする記述はない。
- [x] 2026-12-22、Zenodoの公開記録をキャッシュを避けたAPI取得で確認した。日英の説明文に正しい1.3.6の固定版DOIがあり、1.3.5のDOIに関する一文は削除され、日本語は「全バージョン共通のDOI」となっている。
- [x] 2026-12-22、利用者が正式版・公開開発版のHomeとCiteをブラウザで開き、両アプリに1.3.6の固定版DOIが表示されることを確認した。この環境の自動ブラウザでは公開アプリを読み込めなかったため、利用者による確認として記録する。
- [x] 以下のv1.3.5の記録と既存のmetadata draftを履歴として保持した。

### v1.3.5（2026-10-17）

- [x] 公開ページ範囲、v1.3.5のメタデータ、英日README・manualの表現、来歴記録、release draftを確認した。
- [x] review済み候補について、Python 3.10 / 3.12のCI、repository-health確認、wheel buildが通過した。
- [x] review済みの`seawater_map` commit
  `193346d012e9bbae5d2e8e5f283ac4b4d512eeda`から、tag `v1.3.5`でGitHub Releaseを作成した。
- [x] 対応するZenodo archiveを確認し、固定版DOI
  <https://doi.org/10.5281/zenodo.23428743>をcitationとpaperのファイルへ記録した。

### Release candidate 1.3.4（2026-09-28）

- [x] 最終試験にPython 3.12／Streamlit 1.63／Plotly 5.24環境を使用した。
- [x] `python -m pytest -q test`完了：**302 passed、1 warning**。warningはclass-scoped fixtureに関するPytestの将来非推奨通知であり、アプリ試験の失敗ではない。保守上の対応項目として残す。

### 既に行った手動smoke確認（release commit後に再確認する）

以下はRelease candidateの確認中に完了した探索的な手動確認である。有用な根拠ではあるが、commit済みの
安定版Releaseとdeploymentに対する最終手動確認の代わりにはしない。

- [x] Homeが開き、ローカル専用の`99_Environment_Check.py`が公開sidebarに表示されなかった。
- [x] Mapping、T–S Diagram、Depth Profileがアプリケーションerrorなしで開き、データ選択と
      `Apply settings`で表示結果が更新された。
- [x] Mappingの背景tileが表示された。
- [x] アプリケーションerror画面は出なかった。ローカル絶対pathとcredentialらしき値については、
      別途、公開fileとwheelの静的監査を行った。

- [ ] 想定したPython環境が有効であることを確認する。
- [ ] Python 3.10／Streamlit 1.55.0とPython 3.12／Streamlit 1.63.0の両方を検証する。いずれもPlotly 5.24を使用する。
- [ ] `requirements.txt`とビルドしたwheelで、Streamlitの依存指定が1.55.0以上・1.63.0以下になっていることを確認する。
- [ ] 必要に応じてローカル環境チェッカーを実行する。

```bash
streamlit run tools/env_check_streamlit.py
```

- [ ] Release記録に必要なら、環境レポートをCSVまたはPDFで保存する。

## 2. 基本起動

- [ ] ローカルでアプリを起動する。

```bash
streamlit run home.py
```

- [ ] `home.py`が正常に開くことを確認する。
- [ ] アプリの版番号と日付が、確認中の公開状態と一致することを確認する。
- [ ] HomeのMain、About、Data Sources、Manual、Update History、および該当する日本語情報が開くことを確認する。

## 3. サイドバーとフィルター

- [ ] サイドバーに`Data filtering`が表示される。
- [ ] `Apply settings`を押す説明が表示される。
- [ ] `Area filter preset`でLongitude／Latitudeの初期範囲が変わる。
- [ ] area preset選択後もLongitude／Latitude sliderを手動調整できる。
- [ ] フィルター変更後に`Apply settings`で図が更新される。
- [ ] `Details and statistics of filtered data`が開き、CSV exportできる。

## 4. 主な可視化ページ

各ページを開き、簡単な視覚確認を行う。

- [ ] `03_[Interactive]_2Dplus_Visualizer.py`
- [ ] `04_[Interactive]_3D_4D_Visualizer.py`
- [ ] `05_[Utils]_User_Data_Check_Quick_Visualizer.py`
- [ ] `06_[Utils]_Data_Overlap_Check.py` — 監査を実行し、Strong／Review結果と3種類の監査CSV downloadを確認する。
- [ ] `31_Salinity-d18O_Relationship.py`
- [ ] `32_Isotope_Hydrographic_Mapping.py`
- [ ] `34_T-S_diagram.py`
- [ ] `35_Custom_Parameter_Plot.py`
- [ ] `37_Depth_Profile.py`
- [ ] `53_Vertical_Section_Visualizer.py`
- [ ] `80_Correlation_Overview.py`

各ページで以下を確認する。

- [ ] データソースを選択できる。
- [ ] `Apply settings`後にフィルターが反映される。
- [ ] 主な図がエラーなく描画される。
- [ ] caption、help、labelが理解できる。
- [ ] 該当する場合、`Sampling Location Map`が正しく描画される。
- [ ] 該当する場合、`Map controls`と`Map style`が動作する。
- [ ] 明らかな文字重なりやレイアウト崩れがない。
- [ ] 公開候補のMappingでv1.3.6が出力したJSONを復元し、NASA GISSの `(X)` 除外に既定のオンを適用した案内を確認する。明示的にオフで保存したJSONはオフで復元すること、散布図とCSVに観測と原典注記が残ること、コンターCSVの補間への採否と理由がマーカーの表示状態と区別されることも確認する。

## 5. 図の出力

- [ ] 2D Matplotlib図の下に`Download image`が表示される。
- [ ] ダウンロードしたPNGが正常に開く。
- [ ] 特にDepth Profileで、図タイトルがダウンロード画像内に収まる。
- [ ] ファイル名が妥当で、危険な文字を含まない。
- [ ] 今回のReleaseで、Plotly図・地図の画像出力をPlotly modebarのcamera/exportに任せるか判断する。

## 6. ユーザーデータのアップロード

- [ ] 同梱するゼロ値サンプル`local_data/user_data.xlsx`が`User Excel data`と表示され、browser uploadのsession stateに入らず、各参照sourceへ1回だけ追加される。
- [ ] 公開サンプルに研究者の測定値が含まれず、研究者所有データは外部path経由で設定する。
- [ ] 統合betaのupload workflowが動作する。
- [ ] アップロードデータが参照データと視覚的に区別できる。
- [ ] アップロードデータがsession内だけに保持され、ディスク・server storageへ保存されない。
- [ ] 対応する一般的な列aliasが標準化される。
- [ ] 対応するページでアップロードデータの品質summaryが見える。
- [ ] User Data Check & Quick VisualizerがCSV/XLSX uploadを受け入れ、session内だけで扱う。

## 7. ローカル専用・開発ページ

- [x] `pages/99_Environment_Check.py`を公開repository・deploymentから除外し、ローカル開発作業コピーにだけ残す。
- [x] `pages/05_[Utils]_User_Data_Check_Quick_Visualizer.py`は、アップロード起点の品質確認と2D/3D/4D探索用の公開User Data Check & Quick Visualizerである。
- [ ] 開発／テストdeploymentを確認する場合は、`pages/90_Integrated_Visualizer_beta.py`が
      実験的機能として明確に表示されることを別途確認する。これは安定版の受入項目ではなく、
      安定版`seawater_map`アプリケーションと利用者向けドキュメントwebsiteから除外する。
- [ ] betaページを公開、非表示、または実験的機能として文書化するか判断する。
- [ ] 非公開メモとEnvGeoプロジェクト独自の未公表・利用制限付きデータが公開deployment filesに含まれないことを確認する。第三者データは記録された出典と公開・利用条件に照らして確認する。

## 8. テスト

- [ ] 基本テスト群を実行する。

```bash
pytest -q test/test_envgeo_utils.py test/test_repository_health.py
```

- [ ] GitHub Release準備時は広いテスト群を実行する。

```bash
pytest
```

- [ ] skipまたはexpected-failing testを確認する。
- [ ] 意図したpage list変更でtestが失敗する場合は、testを更新するか理由を記録する。

## 9. 文書

- [x] `README.md`が現在の公開状態を反映することを確認した。
- [x] `README_Japanese.md`が現在の公開状態を反映することを確認した。
- [x] ローカル正本に[英語](validation_summary.md)と[日本語](validation_summary_Japanese.md)の検証要約を追加し、要約間の言語切替を確認した。
- [ ] 公開候補と検証対象のソース `c5c87f7` を比較する。差分があれば内容を確認し、必要に応じて要約の適用範囲と最終更新日を更新する。コミットとリリースタグのリンクが開き、要約で検証対象のソース版とv1.3.6のタグ・公開済みwheelが区別されていることを確認する。
- [ ] 要約がGitHubに反映された時点で、両READMEの絶対URLが対応する要約を開くことを確認する。PyPI向けのパッケージ説明でも英語READMEのリンクを確認する。
- [ ] 公開対象のファイルと配布物に、非公開の検証記録が含まれていないことを確認する。
- [x] `data_text/update_log.md`に最新の未公開変更があることを確認した。
- [x] `data_text/update_log_Japanese.md`に最新の未公開変更があることを確認した。
- [x] beta、archive、ローカル開発ページが明確に説明されていることを確認した。
- [x] 引用・データソースの案内が理解できることを確認した。
- [x] 精査済みmanualを基に、図付きの英日静的ドキュメントwebsiteを作成した。安定版の公開範囲だけを説明し、private path、個人データ、token、内部記録を含めないことを確認した。
- [x] GitHub Pagesでドキュメントwebsiteを公開し、公開URL、navigation、図、linkを確認した：<https://envgeo.github.io/seawater_map/>。
- [ ] 安定版URL、release version、公開ページ範囲、ドキュメントURL、Zenodo DOIが確定した後に、研究室websiteを更新する。安定版`seawater_map`の説明と一致させ、対象となる正式版で確認した件数と出典、ユーザーデータのアップロード／プロット機能を記載する。旧いversion番号、DOIの保留表現、安定版から除外したページの説明を残さない。

## 10. GitHub Release準備

- [ ] repositoryの送付先とbranchを確認する。
- [ ] 一時ファイル、private file、ダウンロード済みreport、ローカルcacheがstageされていない。
- [ ] commit前に変更ファイルを確認する。
- [ ] Release準備の範囲を表す明確なcommit messageを使う。
- [ ] ローカル確認と公開テストdeploymentの確認が終わるまでtagを付けない。

## 11. Streamlit Deployment

- [ ] deployment repositoryに必要なファイルがある。
  - `home.py`
  - `envgeo_utils.py`
  - `pages/`
  - `dataset/`
  - `data/`
  - `data_text/`
  - `coastline/`
  - `requirements.txt`
  - deployment platformが使用する場合は`runtime.txt`
- [ ] 必要なら、除外対象のローカル専用ページが実際に除外されている。
- [ ] deploymentしたアプリを開き、短いsmoke testを繰り返す。
  - Homeが開く。
  - T–Sページが開く。
  - Mappingページが開く。
  - Depth Profileが開く。
  - 含める場合はIntegrated Visualizer betaが開く。

## 12. Package indexでの公開（PyPI）

### v1.3.5の公開記録（2026-10-17）

- [x] review済みのv1.3.5 wheelとsource distributionをTestPyPIへ公開し、
      project pageを確認した。
- [x] 同じreview済みv1.3.5 distributionをPyPIの`envgeo-seawater`として公開し、
      `pip show envgeo-seawater`でversion 1.3.5を確認した。

### 将来のReleaseで再利用する確認項目

- [ ] 想定した最終distribution artifactをbuildし、`twine check`を実行する。
- [ ] TestPyPI project pageでREADMEの表示を確認する。PyPI upload前に、repository内では
      有効でもpackage index上では切れる相対link・画像参照を、必要に応じて永続的な
      GitHubまたはGitHub Pagesの絶対URLへ置換する。TestPyPIの配布fileはimmutableなので、
      そこで見つかった相対linkの不備は、別サービスであるPyPI upload前に最終sourceで修正する。
- [ ] 想定artifactをTestPyPIへuploadし、新しいmacOS environmentでinstallする。
      必要なcompiled geospatial prerequisiteだけをconda-forgeから入れ、その後に
      `pip`で本packageをinstallする。
- [ ] TestPyPI installationからappを起動し、短いsmoke testを繰り返す。
- [ ] 最終tagの確認後、同じreview済みartifactをPyPIの`envgeo-seawater`として公開する。
      Trusted Publishingまたは安全な手動uploadを使用し、PyPI tokenをcommitしない。
- [ ] 新しいmacOS environmentで`pip install envgeo-seawater`と起動確認を再現する。
- [ ] conda-forge recipe/feedstockは有用な後続改善とする。ただしPyPI経路を確認できれば、
      Releaseのblockerとはしない。

## 13. Zenodo／DOI準備

- [ ] GitHub Release作成前に、`seawater_map` GitHub repositoryをZenodoで有効化し、
      tag付きReleaseが自動archiveされるようにする。
- [ ] Zenodo archiveを作る前にGitHub Releaseが最終版であることを確認する。
- [ ] title、author、affiliation、license、descriptionを確認する。
- [ ] archive版がRelease tagと一致する。
- [ ] wheel SHA-256を記録する場合は、clean tagged checkoutから再作成したwheelの値だけを使う。
      CI wheel artifactは確認根拠であり、ReleaseまたはZenodoの配布fileではない。
- [ ] archive作成後に、固定版DOIと全バージョン共通のDOIをREADMEとcitation filesへ記録する。
      DOIを事前予約しない限り、このfollow-up document commitはimmutableなtag付きarchiveには含まれない。

## 14. 公開後の次作業

- [ ] pytest coverageが形式だけでなく意味のあるものか確認する。
- [ ] reviewerに十分な例と利用者文書があることを確認する。
- [ ] clean environmentでinstallation instructionsを再現できることを確認する。
- [ ] citation instructionsにEnvGeo-Seawaterと元データ提供者の両方を含める。
