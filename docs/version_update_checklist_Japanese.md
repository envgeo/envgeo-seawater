# 版番号更新チェックリスト

EnvGeo-Seawaterの新しい版を準備するたびに使う、再利用用のチェックリストです。
`release_checklist_Japanese.md`を補完します。この文書は版番号、文書、公開状態のずれを防ぎ、
個別リリースの検証根拠はrelease checklist側に記録します。

review済みstable commit、GitHub Release、意図したarchive状態が揃うまで、公開済み安定版とは
表現しません。過去のZenodo固定版DOIを新しい版に流用しません。

## 1. 公開状態を決める

- [ ] 対象版、候補日、対象repository、公開ページ範囲を記録する。
- [ ] 開発候補と公開済みreleaseを区別する。準備中は候補版と表記し、tag付け前に公開前の時点で公開済みと断定しないrelease用の表現を用意する。固定版DOIは未確定とする。
- [ ] 同期前に各repositoryの公開範囲と文書化された固有差分を確認する。
- [ ] 変更の正本を明確にし、過去のリリース記録を保持する。

## 2. 版メタデータと回帰テストを更新する

- [ ] `pyproject.toml`を更新する。
- [ ] ルートパッケージの`__init__.__version__`を更新し、`pyproject.toml`、
  `envgeo_utils.APP_VERSION`、インストール済みパッケージのメタデータと一致することを確認する。
- [ ] `envgeo_utils.APP_VERSION`と`APP_VERSION_DATE`を更新する。
- [ ] 定義している公開ページの表示用`version`を更新する。
- [ ] `test/test_basic.py`、`test/test_envgeo_utils.py`、その他の固定版テストを更新する。
- [ ] コードとテストから現行版を示す古い文字列を検索する。明示的な履歴記録だけは残す。

## 3. データと再現性の状態を確認する

- [ ] loaderが選ぶ全workbookが対象repositoryに存在し、意図したファイル名であることを確認する。
- [ ] 同梱workbookを変更する場合、loader path、重複・出典catalogue、来歴inventory、再配布監査、workbook notes、checksum記録を一体で更新する。
- [ ] 非公開資料およびEnvGeoプロジェクト独自の未公表・利用制限付きデータを公開repositoryへ入れない。第三者データは出典と公開・利用条件を確認し、公開アクセスだけで再配布許可が得られたとはみなさない。同期前にrepository固有のデータ差分を確認する。

## 4. 利用者向け文書を更新する

- [ ] 次回のPyPI向けwheel・sdistの構築元に、1.3.6公開後のDOI・引用案内の修正を引き継ぎ、アップロード前に両配布物の内容を確認する。`10.5281/zenodo.25512099`は1.3.6の固定版DOIとしてのみ扱い、新しい版の固定版DOIとして表示しない。新しい版の固定版DOIが未発行の場合は未確定と記載し、全バージョン共通のDOIを残す。公開済みPyPI 1.3.6の配布物は変更しない。
- [ ] 英日`README`の対応Python版、公開ページ範囲、公開状態を更新する。
- [ ] `CITATION.cff`と`data_text/citation*.md`を更新する。Zenodo archive前は全バージョン共通のDOIを使い、固定版DOIは保留と明記する。
- [ ] Homeの**Update History**と`data_text/update_log*.md`を更新する。
- [ ] 埋め込みmanual（`data_text/manual*.md`）、ページ別manual、GitHub Pages入口`docs/index*.md`を更新する。
- [ ] tag付け前に、日英README、`CITATION.cff`、`data_text/citation*.md`、Home、`envgeo_utils.APP_VERSION_LABEL`、`docs/index*.md`、日英manualのREADMEと概要、日英ロードマップの公開状態を見直す。tag対象commitでは公開済みと断定せずに版を示し、Zenodo発行までは固定版DOIを未確定とする。
- [ ] `release_metadata_draft*.md`または`release_checklist*.md`に新しいreleaseの記録を追加し、現行状態を示すノートを更新する。過去releaseの記録と証跡は履歴として保持する。

## 5. repositoryを意図的に同期する

- [ ] 確認済みの変更を正本から対象repositoryへ同期し、それぞれの公開範囲を守る。さらに展開する前に変更を検証する。
- [ ] 各cloneで`git status`を確認する。コピーしたファイルが追跡対象か確認し、GitHub Pagesを公開しないrepositoryへ入口ファイルを誤って追加しない。
- [ ] テスト専用asset、安定版で除外する開発ページなど、文書化したclone固有差分を保持する。
- [ ] 簡潔な英日`ROADMAP.md` / `ROADMAP_Japanese.md`を各repositoryで同期し、
  詳細な計画記録が安定版releaseにstageされていないことを確認する。

## 6. 候補を検証する

- [ ] 変更コードと版番号アサーションのfocused testをローカルで実行する。
- [ ] repository health testを実行し、安定版repositoryからwheelを構築する。
- [ ] 影響する各repositoryでPython 3.10 / 3.12のCIが緑であることを確認する。
- [ ] Home、フィルター、地図、アップロード、変更ページをCloudで短く確認する。文書サイト更新後はGitHub Pagesも確認する。

## 7. 公開し、archiveメタデータを確定する

- [ ] review済みの安定版`seawater_map`をcommit・pushし、正確なcommit SHAを記録する。
- [ ] tag付け前に、最終commitのrelease表記、未確定DOI、テスト、配布内容、公開範囲を確認し、最終CI結果を記録する。
- [ ] そのcommitからGitHub Releaseとtag（例：`v1.3.5`）を作成する。
- [ ] PyPI公開は、その配布を今回のrelease計画に含める場合だけ行う。
- [ ] Zenodoがtag付きreleaseをarchiveするのを待ち、全バージョン共通のDOIとは別に、新しい固定版DOIを記録する。
- [ ] 引用文、README、更新履歴、release metadataへDOIだけの最終更新を行い、CI・デプロイ済みアプリ・GitHub Pagesを再確認する。
- [ ] 実際の公開日、Release URL、tag、CIの根拠、配布物情報、発行された固定版DOIを、確定後に記録する。未確定の項目は保留とし、過去の公開記録は保持する。

## 完了記録

release notesまたはmetadata draftへ、次を記録します。

- 対象版と公開日
- stable commit SHAとGit tag
- GitHub Release URL
- Zenodo固定版DOIと全バージョン共通のDOI
- 必要に応じたCI結果・URL、wheel名・checksum
- repository固有の除外項目・保留項目
