"""Shared compatibility checks for saved page settings.

ページ設定の保存・復元に共通する互換性確認とダウンロード処理。
"""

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


# =============================================================================
# Prepared settings download / 準備済み設定のダウンロード
# =============================================================================
def render_settings_download(label, data, filename, *, key):
    """Prepare a snapshot in a modal before allowing its download.

    準備した設定をダイアログ内で固定し、更新中の古いJSONの保存を防ぐ。
    """
    if st.button('Prepare settings JSON', key=f'{key}_prepare'):
        @st.dialog('Download prepared settings')
        def download_dialog():
            st.caption('This file contains the settings just prepared. Close this window to change settings.')
            st.download_button(label, data, file_name=filename, mime='application/json', key=key)
        download_dialog()
