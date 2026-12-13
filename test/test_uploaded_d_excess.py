import io
import pandas as pd
import envgeo_utils as u


def test_uploaded_d_excess_preserved_and_calculated_after_csv_reimport():
    source = pd.DataFrame({'d_excess': [99, 7, None], 'd18O': [-1, -1, -1], 'dD': [-7, None, -8]})
    result = u.prepare_uploaded_data(source)
    assert result[u.UPLOADED_D_EXCESS_ORIGINAL].iloc[:2].tolist() == [99, 7]
    assert result['d-excess'].iloc[0] == 1
    assert pd.isna(result['d-excess'].iloc[1])
    assert 'd-excess (calculated)' not in result
    assert 'd-excess (method)' not in result
    reread = u.prepare_uploaded_data(pd.read_csv(io.StringIO(result.to_csv(index=False))))
    assert reread[u.UPLOADED_D_EXCESS_ORIGINAL].iloc[:2].tolist() == [99, 7]
    assert reread['d-excess'].iloc[0] == 1
    assert pd.isna(reread['d-excess'].iloc[1])
    assert u.apply_uploaded_column_mapping(reread, {})[u.UPLOADED_D_EXCESS_ORIGINAL].iloc[:2].tolist() == [99, 7]


def test_without_input_d_excess_does_not_reclassify_calculated_as_original():
    df = u.prepare_uploaded_data(pd.DataFrame({'d18O': [-1], 'dD': [-7]}))
    again = u.prepare_uploaded_data(df)
    assert pd.isna(again[u.UPLOADED_D_EXCESS_ORIGINAL].iloc[0])
    assert again['d-excess'].iloc[0] == 1


def test_legacy_csv_original_retained_even_if_uploaded_was_selected():
    df = pd.DataFrame({'d-excess': [99, 7], 'd-excess (uploaded)': [99, 7], 'd-excess (calculated)': [1, None], 'd-excess (method)': ['Uploaded', 'Uploaded'], 'd18O': [-1, -1], 'dD': [-7, None]})
    result = u.prepare_uploaded_data(df)
    assert result[u.UPLOADED_D_EXCESS_ORIGINAL].tolist() == [99, 7]
    assert result['d-excess'].iloc[0] == 1
    assert pd.isna(result['d-excess'].iloc[1])
    assert result['d-excess (method)'].tolist() == ['Uploaded', 'Uploaded']
