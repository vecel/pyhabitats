import numpy as np
import pytest

from pyhabitats.habitats_extractor import HabitatsExtractor


@pytest.fixture
def extractor() -> HabitatsExtractor:
    return HabitatsExtractor()

@pytest.fixture
def image_fixture() -> np.ndarray:
    return np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

@pytest.fixture
def mask_fixture() -> np.ndarray:
    return np.array([[0, 1, 1], [1, 1, 1], [1, 1, 0]])

@pytest.fixture
def shaped_image(request):
    shape = request.param
    return np.zeros(shape)

@pytest.fixture
def shaped_mask(request):
    shape = request.param
    return np.ones(shape)
    

@pytest.mark.parametrize("invalid_image", [123, None, [], {}, set()])
def test_raises_type_error_when_image_input_has_invalid_type(extractor, invalid_image, mask_fixture):
    with pytest.raises(TypeError, match="Image argument must be a numpy array"):
        extractor.execute(
            image=invalid_image,
            mask=mask_fixture,
            n_habitats=3,
            algorithm="kmeans"
        )

@pytest.mark.parametrize("invalid_mask", [123, None, [], {}, set()])
def test_raises_type_error_when_mask_input_has_invalid_type(extractor, image_fixture, invalid_mask):
    with pytest.raises(TypeError, match="Mask argument must be a numpy array"):
        extractor.execute(
            image=image_fixture,
            mask=invalid_mask,
            n_habitats=3,
            algorithm="kmeans"
        )

def test_raises_value_error_when_mask_is_non_binary(extractor, image_fixture, mask_fixture):
    non_binary_mask = mask_fixture.copy()
    non_binary_mask[0, 0] = 2

    with pytest.raises(ValueError, match="values other than 0 and 1"):
        extractor.execute(
            image=image_fixture,
            mask=non_binary_mask,
            n_habitats=3,
            algorithm="kmeans"
        )

@pytest.mark.parametrize("invalid_habitats", [3.14, "3", None, []])
def test_raises_type_error_when_habitats_number_has_invalid_type(extractor, image_fixture, mask_fixture, invalid_habitats):
    with pytest.raises(TypeError, match="Argument 'n_habitats' must be an integer or a tuple"):
        extractor.execute(
            image=image_fixture,
            mask=mask_fixture,
            n_habitats=invalid_habitats,
            algorithm="kmeans"
        )

def test_raises_value_error_when_n_habitats_range_starts_with_zero(extractor, image_fixture, mask_fixture):
    with pytest.raises(ValueError, match="First element of range provided with 'n_habitats' must be greater than one."):
        extractor.execute(
            image=image_fixture,
            mask=mask_fixture,
            n_habitats=(0, 2),
            algorithm="kmeans"
        )

def test_raises_value_error_when_n_habitats_is_invalid_range(extractor, image_fixture, mask_fixture):
    with pytest.raises(
        ValueError, 
        match="Range provided in 'n_habitats' must be non-empty. Second element must be greater than the first one."
    ):
        extractor.execute(
            image=image_fixture,
            mask=mask_fixture,
            n_habitats=(4, 1),
            algorithm="kmeans"
        )

def test_raises_value_error_when_algorithm_is_invalid(extractor, image_fixture, mask_fixture):
    with pytest.raises(ValueError, match="Supported algorithms are 'kmeans' and 'gmm' only"):
        extractor.execute(
            image=image_fixture,
            mask=mask_fixture,
            n_habitats=3,
            algorithm="invalid"
        )

def test_raises_value_error_when_criterion_is_invalid(extractor, image_fixture, mask_fixture):
    with pytest.raises(ValueError, match="Supported criterions are"):
        extractor.execute(
            image=image_fixture,
            mask=mask_fixture,
            n_habitats=(3, 5),
            algorithm="kmeans",
            criterion="invalid"
        )

def test_raises_value_error_when_n_habitats_is_a_number_less_than_two(extractor, image_fixture, mask_fixture):
    with pytest.raises(ValueError, match="Argument 'n_habitats' must be an integer greater than one or a range of integers."):
        extractor.execute(
            image=image_fixture,
            mask=mask_fixture,
            n_habitats=1,
            algorithm="kmeans"
        )

@pytest.mark.parametrize("shaped_image,shaped_mask", [((4, 4, 2, 3), (4, 4)), ((2, 6), (4, 4, 4))], indirect=True)
def test_raises_value_error_when_image_and_mask_have_incompatible_dimensions(extractor, shaped_image, shaped_mask):
    with pytest.raises(ValueError, match="Image must have either same dimensions as mask or one more"):
        extractor.execute(
            image=shaped_image,
            mask=shaped_mask,
            n_habitats=2,
            algorithm="kmeans"
        )

@pytest.mark.parametrize("shaped_image,shaped_mask", [((4, 2), (4, 4))], indirect=True)
def test_raises_value_error_when_image_shape_is_incompatible_with_mask_shape(extractor, shaped_image, shaped_mask):
    with pytest.raises(ValueError, match="Image leading dimensions have to match mask dimensions"):
        extractor.execute(
            image=shaped_image,
            mask=shaped_mask,
            n_habitats=2,
            algorithm="kmeans"
        )

def test_raises_value_error_when_information_criterion_is_used_with_kmeans(extractor, image_fixture, mask_fixture):
    with pytest.raises(
        ValueError,
        match="Criteria 'aic' and 'bic' are supported for 'gmm' algorithm only.",
    ):
        extractor.execute(
            image=image_fixture,
            mask=mask_fixture,
            n_habitats=2,
            algorithm="kmeans",
            criterion="aic"
        )

def test_raises_value_error_when_habitats_range_starts_with_one(extractor, image_fixture, mask_fixture):
    with pytest.raises(
        ValueError, 
        match="First element of range provided with 'n_habitats' must "
            "be greater than one."
    ):
        extractor.execute(
            image=image_fixture,
            mask=mask_fixture,
            n_habitats=(1, 3),
            algorithm="kmeans",
            criterion="calinski-harabasz"
        )

def test_raises_value_error_when_criterion_is_not_specified_with_habitats_range(extractor, image_fixture, mask_fixture):
    with pytest.raises(
        ValueError, 
        match="Criterion must be specified when 'n_habitats' is a range."
    ):
        extractor.execute(
            image=image_fixture,
            mask=mask_fixture,
            n_habitats=(2, 3),
            algorithm="kmeans",
            criterion=None
        )

def test_logs_warning_when_criterion_is_used_with_static_habitats_number(caplog, extractor, image_fixture, mask_fixture):
    extractor.execute(image_fixture, mask_fixture, n_habitats=2, algorithm="kmeans", criterion="calinski-harabasz")
    assert len(caplog.records) == 1
    log = caplog.records[0]
    assert log.levelname == "WARNING"
    assert "Criterion '['calinski-harabasz']' will be ignored for 'n_habitats' being a number and not a range." in log.msg

def test_fits_algorithm(extractor, image_fixture, mask_fixture):
    habitats = extractor.execute(image_fixture, mask_fixture, n_habitats=2, algorithm="kmeans")
    assert habitats.shape == (3, 3)
    assert len(np.unique(habitats)) == 3

@pytest.mark.parametrize("shaped_image,shaped_mask", [((4, 6, 2), (4, 6))], indirect=True)
def test_habitats_mask_is_coherent_with_input_mask(extractor, shaped_image, shaped_mask):
    habitats = extractor.execute(shaped_image, shaped_mask, n_habitats=2, algorithm="kmeans")
    assert habitats.shape == shaped_mask.shape

# def test_fits_custom_clusterization_algorithm(extractor, image_fixture, mask_fixture, one_habitat_clusterer):
#     habitats = extractor.execute(image_fixture, mask_fixture, habitats_number=2, algorithm=one_habitat_clusterer)
#     # No asserts, we just want this test to pass without raising any exception

@pytest.mark.parametrize("shaped_image,shaped_mask", [((4, 6, 10), (4, 6))], indirect=True)
def test_fits_algorithm_for_high_dimensional_data(extractor, shaped_image, shaped_mask):
    habitats = extractor.execute(shaped_image, shaped_mask, n_habitats=3, algorithm="kmeans")
    assert habitats.shape == (4, 6)

def test_finds_optimal_habitats_number(extractor, image_fixture, mask_fixture):
    extractor.execute(image_fixture, mask_fixture, n_habitats=(2,3), algorithm="gmm", criterion="aic")

    assert hasattr(extractor, "scores")

    df = extractor.scores
    
    assert df is not None
    assert df.ndim == 2
    assert list(df["k"]) == [2, 3]
    assert "aic" in df.columns

@pytest.mark.parametrize(
    "criterion",
    ["calinski-harabasz", "silhouette", "davies-bouldin", "aic", "bic"],
)
def test_uses_scoring_criterions(extractor, image_fixture, mask_fixture, criterion):
    extractor.execute(image_fixture, mask_fixture, n_habitats=(2, 3), algorithm="gmm", criterion=criterion)

def test_raises_value_error_when_criterion_list_is_empty(extractor, image_fixture, mask_fixture):
    with pytest.raises(ValueError, match="Criterion list cannot be empty."):
        extractor.execute(
            image=image_fixture,
            mask=mask_fixture,
            n_habitats=(2, 3),
            algorithm="kmeans",
            criterion=[],
        )

@pytest.mark.parametrize("invalid_criterion", [123, 3.14, {}, ("silhouette",)])
def test_raises_type_error_when_criterion_has_invalid_type(
    extractor, image_fixture, mask_fixture, invalid_criterion
):
    with pytest.raises(TypeError, match="Criterion must be a str, list\\[str\\], or None"):
        extractor.execute(
            image=image_fixture,
            mask=mask_fixture,
            n_habitats=(2, 3),
            algorithm="kmeans",
            criterion=invalid_criterion,
        )

def test_finds_optimal_habitats_number_with_multiple_criteria(extractor, image_fixture, mask_fixture):
    criteria = ["calinski-harabasz", "silhouette", "davies-bouldin"]
    habitats = extractor.execute(
        image=image_fixture,
        mask=mask_fixture,
        n_habitats=(2, 4),
        algorithm="kmeans",
        criterion=criteria,
        random_state=42,
    )

    assert habitats.shape == mask_fixture.shape
    assert list(extractor.scores["k"]) == [2, 3, 4]
    for crit in criteria:
        assert crit in extractor.scores.columns

def test_passes_kwargs_to_model_when_n_habitats_is_range(extractor, image_fixture, mask_fixture):
    habitats = extractor.execute(
        image=image_fixture,
        mask=mask_fixture,
        n_habitats=(2, 3),
        algorithm="kmeans",
        criterion="silhouette",
        random_state=42,
        n_init=5,
    )
    assert habitats.shape == mask_fixture.shape