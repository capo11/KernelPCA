from sklearn.datasets import make_swiss_roll
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA, KernelPCA
import os

def kernel_matrix(X, gamma=1, n=1000):
    # Creates an empty kernel matrix with shape n*n
    kshape = (n,n)
    K = np.zeros(kshape)

    # Computes each entry of the kernel matrix
    for idx in np.ndindex(kshape):
        i = idx[0]
        j = idx[1]
        diff = X[i] - X[j]
        # Computes the quadratic norm
        norm = np.linalg.norm(diff, ord=2)**2
        # Computes the kernel matrix entry
        K[idx] = np.exp(-gamma*norm)
    
    return K

def center_kernel(K, n=1000):
    # Creates the matrix 1N, with size n*n, and with all entries being 1/N
    oneN = np.full([n,n], 1/n)
    # Computes the kernel trick to obtain the matrix K'
    Kprime = K - (oneN @ K) - (K @ oneN) + (oneN @ K @ oneN)
    
    return Kprime

def eigen_decomp(Kprime, n_components=2):
    # Compute eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(Kprime)
    # Sort eigenvalues
    eigvalIndices = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[eigvalIndices]
    eigenvectors = eigenvectors[:, eigvalIndices]
    # Extract top 2 eigenvectors as principal components
    components = eigenvectors[:, :n_components]

    # Computes ratio for explained variance with two components
    ratio = np.sum(eigenvalues[:2])/np.sum(eigenvalues)

    values = {
        "components": components,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "explainedVariance": ratio
    }

    return values

def KPCA(X, gamma=1, n_components=2):
    print("KPCA: Gamma=" + str(gamma))
    print("Computing Kernel Matrix...")
    K = kernel_matrix(X, gamma=gamma)
    print("Centering Kernel Matrix...")
    Kprime = center_kernel(K)
    print("Computing Eigenvalues/Eigenvectors and Extracting Principal Components...")
    values = eigen_decomp(Kprime, n_components=n_components)
    print("Done.")

    return values

def compare_plot(X, PCA_F, KPCA_M, KPCA_F, color):
    # This function is useful to compare Original Data and their representation with Linear PCA, and to compare the "manual" KPCA with the Sklearn one
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12,6))
    axes[0][0].scatter(X[:, 0], X[:, 1], c=color, cmap=plt.cm.Spectral)
    axes[0][0].set_title("Original Data")
    axes[0][0].set_xlabel("x")
    axes[0][0].set_ylabel("y")
    axes[0][1].scatter(PCA_F[:, 0], PCA_F[:, 1], c=color, cmap=plt.cm.Spectral)
    axes[0][1].set_title("Linear PCA")
    axes[0][1].set_xlabel("PCA1")
    axes[0][1].set_ylabel("PCA2")
    axes[1][0].scatter(KPCA_M['components'][:, 0], KPCA_M['components'][:, 1], c=color, cmap=plt.cm.Spectral)
    axes[1][0].set_title("Manual KPCA")
    axes[1][0].set_xlabel("KPCA1")
    axes[1][0].set_ylabel("KPCA2")
    axes[1][1].scatter(KPCA_F[:, 0], KPCA_F[:, 1], c=color, cmap=plt.cm.Spectral)
    axes[1][1].set_title("Sklearn KPCA")
    axes[1][1].set_xlabel("KPCA1")
    axes[1][1].set_ylabel("KPCA2")
    fig.tight_layout()
    plt.show()
    os.system('cls')

def gamma_plot(X, color):
    # This function takes different values for gamma and computes KPCA for each of them
    # The function then compares the values obtained by different KPCAs, also comparing their explained variance with 2 PCs
    gammas = [0.1, 1, 5, 10, 50]
    # gammas = [10, 20, 30, 40, 50]
    valuesArray = []
    for gamma in gammas:
        # print(gamma)
        values = KPCA(X=X, gamma=gamma)
        os.system('cls')
        valuesArray.append(values)
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(10,5))
    axes[0][0].scatter(X[:, 0], X[:, 1], c=color, cmap=plt.cm.Spectral)
    axes[0][0].set_title("Original Data")
    axes[0][0].set_xlabel("PC1")
    axes[0][0].set_ylabel("PC2")
    axes[0][1].scatter(valuesArray[0]['components'][:, 0], valuesArray[0]['components'][:, 1], c=color, cmap=plt.cm.Spectral)
    axes[0][1].set_title("KPCA, Gamma=" + str(gammas[0]) + "\n Variance:" + str(round(valuesArray[0]['explainedVariance'], 3)))
    axes[0][1].set_xlabel("KPC1")
    axes[0][1].set_ylabel("KPC2")
    axes[0][2].scatter(valuesArray[1]['components'][:, 0], valuesArray[1]['components'][:, 1], c=color, cmap=plt.cm.Spectral)
    axes[0][2].set_title("KPCA, Gamma=" + str(gammas[1]) + "\n Variance:" + str(round(valuesArray[1]['explainedVariance'],3)))
    axes[0][2].set_xlabel("KPC1")
    axes[0][2].set_ylabel("KPC2")
    axes[1][0].scatter(valuesArray[2]['components'][:, 0], valuesArray[2]['components'][:, 1], c=color, cmap=plt.cm.Spectral)
    axes[1][0].set_title("KPCA, Gamma=" + str(gammas[2]) + "\n Variance:" + str(round(valuesArray[2]['explainedVariance'],3)))
    axes[1][0].set_xlabel("KPC1")
    axes[1][0].set_ylabel("KPC2")
    axes[1][1].scatter(valuesArray[3]['components'][:, 0], valuesArray[3]['components'][:, 1], c=color, cmap=plt.cm.Spectral)
    axes[1][1].set_title("KPCA, Gamma=" + str(gammas[3]) + "\n Variance:" + str(round(valuesArray[3]['explainedVariance'],3)))
    axes[1][1].set_xlabel("KPC1")
    axes[1][1].set_ylabel("KPC2")
    axes[1][2].scatter(valuesArray[4]['components'][:, 0], valuesArray[4]['components'][:, 1], c=color, cmap=plt.cm.Spectral)
    axes[1][2].set_title("KPCA, Gamma=" + str(gammas[4]) + "\n Variance:" + str(round(valuesArray[4]['explainedVariance'],3)))
    axes[1][2].set_xlabel("KPC1")
    axes[1][2].set_ylabel("KPC2")
    fig.tight_layout()
    plt.show()
    
def explained_variance_plot(eigenvalues):
    # The function creates a plot of all the explained variance ratios with all the possible values for the number of principal components
    # The plot also has a line for the variance explained by KPCA with 2 PCs
    tworatio = np.sum(eigenvalues[:2])/np.sum(eigenvalues)
    ratios = []
    for i in range(len(eigenvalues)):
        ratio = np.sum(eigenvalues[:i])/np.sum(eigenvalues)
        ratios.append(ratio)
    plt.plot(ratios)
    plt.suptitle("Explained Variance Plot")
    plt.title("Explained Variance with 2 components:" + str(round(tworatio, 3)))
    plt.xlabel("PC")
    plt.ylabel("Explained Variance")
    # plt.xticks(np.arange(0, 1000, 100))
    plt.yticks(np.arange(0, 1, 0.1))
    plt.xticks([2, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000])
    plt.axvline(x=2, linestyle="--", color="red")
    plt.grid()
    plt.show()


def main():
    # Parameters and Dataset initialization
    gamma = 10
    samples = 1000
    n_components = 2
    X, color = make_swiss_roll(n_samples=samples, noise=0.05, random_state=42)
    X = X[:, [0, 2]]

    # Computing Linear PCA
    pca_function = PCA(n_components=n_components)
    pca_values = pca_function.fit_transform(X)

    # Computing "Manual" KPCA
    kpca_manual_values = KPCA(X, gamma=gamma, n_components=n_components)

    # Computing Sklearn KPCA
    kpca_function = KernelPCA(n_components=n_components, kernel="rbf", gamma=gamma)
    kpca_function_values = kpca_function.fit_transform(X)

    # Comparing Original Data, Linear PCA, "Manual" KPCA and Sklearn KPCA
    compare_plot(X, pca_values, kpca_manual_values, kpca_function_values, color)

    # Comparing "Manual" KPCA results with different gamma values
    gamma_plot(X, color)

    # Plotting Explained Variance
    explained_variance_plot(kpca_manual_values['eigenvalues'])


if __name__ == "__main__":
    main()