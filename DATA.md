# Data dictionary

[UCI Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), E. Alpaydin and C. Kaynak. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The JSON export splits and reformats the scikit-learn digits subset. Each training array contains eight rows of eight ink intensities, left to right from the upper left corner. The corresponding entry in labels is the writer's intended digit. Samples contain held-out pixels and their labels. In scores, confusion matrix rows are actual labels and columns are predicted labels in ascending order, 0 through 9.
