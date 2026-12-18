# Task 2. CI/CD

The Data Science team of your company has developed a revolutionary model that classifies any data as TRUE with around ~75% accuracy, however they still see some improvements available and are asking you to provide them with some tools to quickly iterate on different configurations of the model to be deployed on production.

## Goal

Based on the initial code provided by the data science, provide them with a git(hub/lab) repository that is configured with the required CI/CD pipeline so they can quickly iterate on their revolutionary model.

To guarantee the highest standards on the model quality, the following steps must be carried before a model is accepted as valid (If any of them failed, the rest are cancelled and the model is treated as invalid):

- A linter/formatter/type checker must pass on all code AND tests, the company standard is ruff for linting + formatting and ty for type checking.
- The pytest unit tests pass successfully.
- A new model version is trained.
- The accuracy, precision and recall are computed on the validation set, if any of them drop below 80% the model is not good enough for production.

If any of them failed, the pipeline must fail immediately, cancelling any future tasks.

If all steps pass, a simple and small HTML file with the latest validation scores and model details is created and deployed in git(hub/lab) pages.

(Optional) Also, your boss let you know that it would be great if the system could keep an historic of previous runs on the HTML file. To hold this data, the may be committed directly to the repository while training.

## Guidelines

- No need to modify any of the provided code, focus on the CI/CD pipeline.
- Do not focus on the style of the html of the model status.
- You may, and are encourage, to create reusable scripts that are used inside the pipeline, but can also be run locally.

## Deliverable

A document that contains:

- A link to a public git(hub/lab) repository that contains the requested CI/CD pipeline and other relevant code. (Optionally, you can keep the repository private and provide me access to @jfaldanam at git(hub/lab))
- A link to the git(hub/lab) pages that shown the latest passed run of the CI/CD pipeline.

Starter code: mlops-advanced.zip
