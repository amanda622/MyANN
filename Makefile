.PHONY: install data train predict test lint docker

install:        ## Install the package with dev dependencies
	pip install -e ".[dev]"

data:           ## Regenerate the synthetic regression dataset
	python scripts/make_regression_data.py

train:          ## Train the example Iris classifier into models/
	myann train --data data/iris.csv --target species --out models/iris.pt

predict:        ## Predict one Iris sample with the trained model
	myann predict --model models/iris.pt \
		--input '{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}'

test:           ## Run the test suite
	pytest

lint:           ## Lint with ruff
	ruff check .

docker:         ## Build the Docker image
	docker build -t myann:latest .
