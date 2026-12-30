"""Shared compatibility checks for saved page settings.

ページ設定の保存・復元に共通する互換性確認とダウンロード処理。
"""

from ntpath import basename

import streamlit as st


# =============================================================================
# App version compatibility / アプリのバージョン互換性
# =============================================================================
def app_version_status(saved, current):
    """Compare saved and current versions; reject invalid metadata.

    保存時の版を現在の版と比べ、未記録・一致・相違を返す。
    """
    if saved is None:
        return 'missing'
    if not isinstance(saved, str) or not saved or len(saved) > 100:
        raise ValueError('Invalid app version.')
    return 'match' if saved == current else 'different'


# Optional upload source note / アップロード元の任意の備考
# =============================================================================
def upload_basename(filename):
    """Return a portable basename for a source note. / パスを除いたファイル名を備考用に返す。"""
    if not isinstance(filename, str):
        return None
    name = basename(filename)
    if name in ('', '.', '..') or not name.isprintable() or basename(name) != name:
        return None
    return name


def record_uploaded_filename(settings, filename, *, has_upload=None):
    """Record the name alongside settings without changing input matching.

    ファイル名は備考として記録し、入力データの照合には使わない。
    """
    if has_upload is None:
        has_upload = settings.get('upload') is not None
    if has_upload and (name := upload_basename(filename)) is not None:
        settings['uploaded_filename'] = name


def validate_uploaded_filename(settings):
    """Accept older files without a filename note. / ファイル名の備考がない旧設定も受け付ける。"""
    if 'uploaded_filename' in settings:
        name = settings['uploaded_filename']
        if not isinstance(name, str) or upload_basename(name) != name:
            raise ValueError('Invalid uploaded filename note: use a filename without a path.')


# =============================================================================
# Settings load and export controls / 設定の読み込みと書き出し
# =============================================================================
def sidebar_load_settings(slot, *, key):
    """Place restore controls in a common frame. / 設定の復元欄を共通の枠に置く。"""
    container = slot.container(border=True, key=key)
    container.subheader('Load settings')
    return container


def render_settings_text(data, filename, *, key):
    """Show and save the same bytes as the JSON export. / JSONと同じ内容を表示・保存する。"""
    with st.expander('Current settings (text)', expanded=False):
        _render_settings_text_body(data, filename, key=key)


def _render_settings_text_body(data, filename, *, key):
    st.code(data.decode('utf-8'), language='json', height=320, wrap_lines=True)
    st.download_button(
        'Download settings (TXT)', data,
        file_name=f"{filename.removesuffix('.json')}.txt", mime='text/plain',
        key=f'{key}_text', on_click='ignore',
    )


def _show_prepared_settings_dialog(label, data, filename, *, key):
    @st.dialog('Download prepared settings')
    def download_dialog():
        st.caption('This file contains the settings just prepared. Close this window to change settings.')
        st.download_button(label, data, file_name=filename, mime='application/json', key=key)
    download_dialog()


def render_settings_download(label, data, filename, *, key):
    """Prepare a snapshot in a modal before allowing its download.

    準備した設定をダイアログ内で固定し、更新中の古いJSONの保存を防ぐ。
    """
    if st.button('Export current settings as JSON', key=f'{key}_prepare'):
        _show_prepared_settings_dialog(label, data, filename, key=key)
    render_settings_text(data, filename, key=key)


def render_settings_download_on_demand(label, prepare, *, key):
    """Prepare both formats on request. / 要求時に両形式で共用する設定を用意する。"""
    # Share the payload until a full page rerun. / ページ全体が再実行されるまで同じ出力を使う。
    payload = None
    show_text = False

    @st.fragment
    def render_panel():
        nonlocal payload, show_text
        export_json = st.button('Export current settings as JSON', key=f'{key}_prepare')
        with st.expander('Current settings (text)', expanded=False):
            prepare_text = st.button('Prepare settings text', key=f'{key}_prepare_text')
            if payload is None and (export_json or prepare_text):
                payload = prepare()
            if payload is not None and (show_text or prepare_text):
                show_text = True
                _render_settings_text_body(*payload, key=key)
        if export_json and payload is not None:
            _show_prepared_settings_dialog(label, *payload, key=key)

    render_panel()
