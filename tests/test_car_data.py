import pandas as pd
import pytest

from src.car_data import clean_cars, clean_cars_with_audit, load_car_data, validate_raw_cars


@pytest.fixture
def raw_cars():
    return pd.DataFrame(
        {
            "brand": ["Toyota", "Honda", "Ford"],
            "model": ["Camry", "Civic", "Focus"],
            "model_year": [2020, 2018, 2016],
            "milage": ["25,000 mi", "40,000 mi", "18,500 mi"],
            "fuel_type": ["Gasoline", "Gasoline", "Diesel"],
            "engine": ["2.5L", "2.0L", "1.5L"],
            "transmission": ["Automatic", "Manual", "Automatic"],
            "ext_col": ["White", "Black", "Blue"],
            "int_col": ["Black", "Gray", "Black"],
            "accident": ["None reported", "None reported", "At least 1 accident"],
            "clean_title": ["Yes", "Yes", "Yes"],
            "price": ["$20,000", "$15,500", "invalid"],
        }
    )


def test_clean_cars_parses_numeric_fields_and_drops_invalid_targets(raw_cars):
    cleaned = clean_cars(raw_cars)
    assert len(cleaned) == 2
    assert cleaned["price"].tolist() == [20000, 15500]
    assert cleaned["mileage"].tolist() == [25000, 40000]
    assert cleaned["car_age"].tolist() == [6, 8]
    assert cleaned["price"].gt(0).all()


def test_clean_cars_does_not_mutate_source(raw_cars):
    original = raw_cars.copy(deep=True)
    clean_cars(raw_cars)
    pd.testing.assert_frame_equal(raw_cars, original)


def test_validate_raw_cars_rejects_missing_columns(raw_cars):
    with pytest.raises(ValueError, match="price"):
        validate_raw_cars(raw_cars.drop(columns=["price"]))


def test_validate_raw_cars_rejects_empty_dataframe(raw_cars):
    with pytest.raises(ValueError, match="empty"):
        validate_raw_cars(raw_cars.iloc[0:0])


def test_clean_cars_rejects_non_dataframe():
    with pytest.raises(TypeError, match="DataFrame"):
        clean_cars([{"price": 1000}])


def test_clean_cars_drops_zero_and_negative_prices(raw_cars):
    invalid_targets = raw_cars.copy()
    invalid_targets["price"] = ["$0", "$-100", "$0"]
    assert clean_cars(invalid_targets).empty


def test_clean_cars_accepts_explicit_reference_year(raw_cars):
    cleaned = clean_cars(raw_cars, reference_year=2025)
    assert cleaned["car_age"].tolist() == [5, 7]


def test_clean_cars_drops_non_finite_price_and_model_year(raw_cars):
    raw_cars["price"] = raw_cars["price"].astype(object)
    raw_cars["model_year"] = raw_cars["model_year"].astype(float)
    raw_cars.loc[0, "price"] = float("inf")
    raw_cars.loc[1, "model_year"] = float("-inf")
    cleaned = clean_cars(raw_cars)
    assert cleaned.empty


def test_clean_cars_marks_negative_and_non_finite_mileage_missing(raw_cars):
    raw_cars.loc[0, "milage"] = "-120 mi"
    raw_cars.loc[1, "milage"] = "inf"
    cleaned = clean_cars(raw_cars)
    assert cleaned["mileage"].isna().all()


def test_clean_cars_with_audit_reports_row_retention_and_missing_predictors(raw_cars):
    raw_cars.loc[0, "milage"] = "unknown"
    cleaned, audit = clean_cars_with_audit(raw_cars, reference_year=2026)
    assert len(cleaned) == 2
    assert audit["input_rows"] == 3
    assert audit["retained_rows"] == 2
    assert audit["dropped_invalid_target_rows"] == 1
    assert audit["retained_rows_with_missing_or_invalid_mileage"] == 1
    assert audit["row_retention_percent"] == pytest.approx(66.67)


@pytest.mark.parametrize("reference_year", [True, False, 2026.0, "2026", 1899])
def test_clean_cars_rejects_invalid_reference_year(raw_cars, reference_year):
    with pytest.raises(ValueError, match="reference_year must be an integer"):
        clean_cars(raw_cars, reference_year=reference_year)

def test_clean_cars_with_audit_does_not_mutate_source(raw_cars):
    original = raw_cars.copy(deep=True)
    clean_cars_with_audit(raw_cars, reference_year=2026)
    pd.testing.assert_frame_equal(raw_cars, original)


def test_clean_cars_with_audit_counts_negative_and_nonfinite_mileage(raw_cars):
    raw_cars.loc[0, "milage"] = "-10 mi"
    raw_cars.loc[1, "milage"] = "inf"
    cleaned, audit = clean_cars_with_audit(raw_cars, reference_year=2026)

    assert len(cleaned) == 2
    assert cleaned["mileage"].isna().all()
    assert audit["retained_rows_with_missing_or_invalid_mileage"] == 2
    assert audit["dropped_invalid_target_rows"] == 1
    assert audit["input_rows"] == 3




def test_validate_raw_cars_rejects_duplicate_column_names(raw_cars):
    raw_cars.columns = list(raw_cars.columns[:-1]) + ["brand"]
    with pytest.raises(ValueError, match="duplicate column names"):
        validate_raw_cars(raw_cars)


def test_clean_cars_with_audit_reports_duplicate_source_rows_separately(raw_cars):
    duplicated = pd.concat([raw_cars, raw_cars.iloc[[0]]], ignore_index=True)
    cleaned, audit = clean_cars_with_audit(duplicated, reference_year=2026)
    assert audit["input_rows"] == 4
    assert audit["retained_rows"] == 3
    assert len(cleaned) == 3


def test_clean_cars_with_audit_counts_fractional_year_as_invalid_target(raw_cars):
    raw_cars["model_year"] = raw_cars["model_year"].astype(float)
    raw_cars.loc[0, "model_year"] = 2020.5
    cleaned, audit = clean_cars_with_audit(raw_cars, reference_year=2026)
    assert len(cleaned) == 1
    assert audit["dropped_invalid_target_rows"] == 2


def test_clean_cars_with_audit_separates_missing_and_invalid_mileage(raw_cars):
    raw_cars.loc[0, "milage"] = None
    raw_cars.loc[1, "milage"] = "unknown"
    cleaned, audit = clean_cars_with_audit(raw_cars, reference_year=2026)
    assert len(cleaned) == 2
    assert audit["retained_rows_with_missing_mileage"] == 1
    assert audit["retained_rows_with_invalid_mileage"] == 1
    assert audit["retained_rows_with_missing_or_invalid_mileage"] == 2


def test_clean_cars_with_audit_reports_duplicate_rows_without_dropping_them(raw_cars):
    duplicated = pd.concat([raw_cars, raw_cars.iloc[[0]]], ignore_index=True)
    cleaned, audit = clean_cars_with_audit(duplicated, reference_year=2026)
    assert len(cleaned) == 3
    assert audit["input_rows"] == 4
    assert audit["retained_rows"] == 3
    assert audit["duplicate_source_rows"] == 1


def test_load_car_data_rejects_duplicate_raw_csv_headers(tmp_path):
    path = tmp_path / "duplicate_headers.csv"
    path.write_text(
        "brand, brand ,model,model_year,milage,fuel_type,engine,transmission,ext_col,int_col,accident,clean_title,price\\n"
        "Toyota,Other,Camry,2020,25000,Gas,2.5L,Auto,White,Black,None,Yes,20000\\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate column names after trimming"):
        load_car_data(path)


def test_load_car_data_rejects_blank_raw_csv_headers(tmp_path):
    path = tmp_path / "blank_header.csv"
    path.write_text(
        ",model,model_year,milage,fuel_type,engine,transmission,ext_col,int_col,accident,clean_title,price\\n"
        "Toyota,Camry,2020,25000,Gas,2.5L,Auto,White,Black,None,Yes,20000\\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="blank column names"):
        load_car_data(path)


def test_load_car_data_reads_valid_csv_and_trims_headers(tmp_path, raw_cars):
    path = tmp_path / "valid.csv"
    raw_cars.columns = [f" {column} " for column in raw_cars.columns]
    raw_cars.to_csv(path, index=False)
    loaded = load_car_data(path)
    assert loaded.columns.tolist() == raw_cars.columns.str.strip().tolist()
    assert len(loaded) == len(raw_cars)
