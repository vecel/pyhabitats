from dataclasses import dataclass, field


@dataclass
class Config:
    k_range: tuple[int, int] = (2, 10)
    methods: list[tuple[str, str]] = field(
        default_factory=lambda: [
            ("kmeans", "calinski-harabasz"),
            ("kmeans", "silhouette"),
            ("gmm", "calinski-harabasz"),
            ("gmm", "silhouette"),
            ("gmm", "aic"),
            ("gmm", "bic"),
        ]
    )
    random_state: int = 42
    kwargs: dict = None
