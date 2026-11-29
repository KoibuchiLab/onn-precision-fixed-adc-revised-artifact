import numpy as np
import h5py
import matplotlib.pyplot as plt
plt.style.use('./plotstyle.mplstyle')

## Figure 2

with h5py.File('Fig2.h5', 'r') as f:
    uncorrected = f['Uncorrected matrices'][:]
    corrected = f['Corrected matrices'][:]

## These are current sensor readings from the drivers. Measuring reverse current is equivalent to 0 optical power, so we can clip negative values to 0.
uncorrected = np.maximum(uncorrected, 0)
corrected = np.maximum(corrected, 0)

## Normalize relative power per input vector, then take square root to get electric field amplitude
uncorrected = uncorrected / np.sum(uncorrected, axis=1, keepdims=True)
corrected = corrected / np.sum(corrected, axis=1, keepdims=True)

## Calculate Tr / N to get fidelity
F_uncorrected = np.trace(np.sqrt(uncorrected), axis1=1, axis2=2)/6 
F_corrected = np.trace(np.sqrt(corrected), axis1=1, axis2=2)/6

plt.figure(figsize=(3.4*0.7, 0.7*1.95))
plt.hist(F_corrected, bins=35)
plt.hist(F_uncorrected, bins=35)
plt.xlabel(r'$F = \mathrm{Tr}[U^\dagger_\mathrm{programmed} U_\mathrm{measured}]/N$')
plt.ylabel('Counts')
plt.tight_layout()
plt.show()

plt.rcParams['font.size'] = 5.0
plt.rcParams['xtick.labelsize'] = 5.0
plt.rcParams['ytick.labelsize'] = 5.0

plt.figure(figsize=(0.9*1.4-6/25.4, 0.9*0.65))
plt.hist(F_corrected, bins=35)
plt.xticks([0.94, 0.96, 0.98, 1.0])
plt.tight_layout()
plt.subplots_adjust(bottom=0.3, top=0.9, left=0.24, right=0.9)
plt.show()

## MZI sweep. We plot heater power I*V vs transmission
with h5py.File('Fig2.h5', 'r') as f:
    I = f['Heater current'][:]
    V = f['Heater voltage'][:]
    T = f['Output optical power'][:]

plt.figure(figsize=(30/25.4, 22/25.4))
plt.scatter(I*V,10*np.log10(T/T.max()), color='k', s=3)
plt.ylabel('Transmission (dB)')
plt.xlabel(r'$\phi_1$')
plt.xticks([])
plt.yticks([-40, -30, -20, -10, 0])
plt.tight_layout()
plt.show()

## Figure 3

plt.style.use('./plotstyle.mplstyle')
plt.rcParams['lines.markersize'] = 1

with h5py.File('Fig3.h5', 'r') as f:
    forward_data = f['Forward bias spectrum measurements']
    plt.figure(figsize=(2.0, 1.75))
    key_list = list(forward_data.keys())
    sorted_key_idx = np.argsort([float(x.split(' ')[3]) for x in key_list])
    key_list = [key_list[k] for k in sorted_key_idx]

    for k in key_list:
        wl, out = forward_data[k]['Wavelength'][:], forward_data[k]['Output'][:]
        out /= out.max()
        plt.scatter(wl, out, lw=2)
    plt.xlim([1548, 1549.2])
    plt.yscale('log')
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Transmission (a.u.)')
    plt.tight_layout()
    plt.show()

    reverse_data = f['Reverse bias spectrum measurements']

    d1 = reverse_data['Input laser power -13.01 dBm']
    d2 = reverse_data['Input laser power 12.99 dBm']

    plt.figure(figsize=(2.0, 1.75))
    wl_res = d2['Wavelength'][:][np.argmin(d2['Output'][:])]
    plt.scatter(d1['Wavelength'][:]-wl_res, (d1['Output'][:]/d1['Output'][:].max()))
    plt.scatter(d2['Wavelength'][:]-wl_res, (d2['Output'][:]/d2['Output'][:].max()))
    plt.yscale('log')
    plt.xlabel('Detuning (nm)')
    plt.xlim(-0.1, 0.1)
    plt.tight_layout()
    plt.show()

    function_data = f['Nonlinearity functions']
    params = [(0.075, 0.3),
              (0.15, 0.1),
              (0.15, 0.2),
              (0.15, 0.3),
              (0.2, 0.2),
              (0.2, 0.4)
             ]

    plot_norm = np.max([np.max([x.sum() for x in function_data['Detuning %s nm tap %s' % (detuning, tap)]['Output']]) for detuning, tap in params]) * 1.2

    fig, ax = plt.subplots(nrows=2, ncols=3, figsize=(3, 1.8), sharey='row')
    
    for idx in range(6):
        detuning, tap = params[idx]
        keystring = 'Detuning %s nm tap %s' % (detuning, tap)
        P_in = function_data['Detuning %s nm tap %s' % (detuning, tap)]['Input'][:] / 20
        out_meas = function_data['Detuning %s nm tap %s' % (detuning, tap)]['Output'][:]
        P_out = np.array([x.sum() for x in out_meas]) / plot_norm
        i = idx // 3
        j = idx % 3
        ax[i, j].scatter(P_in, P_out)

    ax[0,0].set_yticks([0, 0.5, 1.0])
    ax[1,0].set_yticks([0, 0.25, 0.5])
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.4)
    plt.show()

## Figure 4

plt.style.use('./plotstyle.mplstyle')
plt.rcParams['lines.markersize'] = 0.5

with h5py.File('Fig4.h5', 'r') as f:
    train_y = f['Vowel data']['train_y'][:]
    train_meas = f['train_data'][:]

    train_vals = []
    loss = []
    for k in range(5000):
        meas = train_meas[:,:,k]
        predicted_values = np.argmax(meas, axis=0)
        expected_values = np.argmax(train_y, axis=0)
        accuracy = np.sum(predicted_values==expected_values) / predicted_values.size * 100
        train_vals.append(accuracy)

        loss_val = -np.sum(train_y * np.log(meas))
        loss.append(loss_val)
    epochs = np.arange(1, 5001)

    fig, ax = plt.subplots(figsize=(3.75, 1.85))
    ax.scatter(epochs, loss)
    ax2 = ax.twinx()
    ax2.scatter(epochs, train_vals, color='#f28e2b')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Cross-Entropy Loss')
    ax2.set_ylabel('Training Accuracy (%)')
    ax2.set_yticks([20,40,60,80])
    plt.tight_layout()
    plt.show()

    def cmatrix(exp, exp_val, pred):
        idx = np.where(exp==exp_val)[0]
        ans = pred[idx]
        accuracies = np.array([np.where(ans==k)[0].size for k in range(6)])
        return accuracies
    vowel_labels = ['ae', 'aw', 'uw', 'er', 'iy', 'ih']

    best_epoch = np.argmax(train_vals)

    train_meas = train_meas[:,:,best_epoch]
    truth = train_y
    pred = np.argmax(train_meas, axis=0)
    exp = np.argmax(truth, axis=0)
    train_matrix = np.zeros((6, 6))
    for k in range(6):
        train_matrix[k] = cmatrix(exp,k, pred)

    fig, ax = plt.subplots(figsize=(2.1,2.1))
    plt.imshow(train_matrix, cmap='Blues')
    for (j,i),label in np.ndenumerate(train_matrix):
        if i==j:
            ax.text(i,j,int(label),ha='center',va='center', color='white')
        else:
            ax.text(i,j,int(label),ha='center',va='center')
    for j in range(6):
        ax.text(j-.25, 6, vowel_labels[j])
        ax.text(-1.25, j, vowel_labels[j])
    ax.text(2.5, 7, 'Predicted', ha='center', va='center')
    ax.text(-2, 2.5, 'Expected', va='center', ha='center', rotation=90)
    overall_accuracy = np.sum(pred==exp)/pred.size*100
    title_str = 'Training Accuracy: %s' % (np.round(overall_accuracy, 1))
    plt.title(title_str + r'%', fontsize=7)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    truth = f['Vowel data']['test_y'][:]
    test_meas = f['test_data']['test after epoch %s' % (best_epoch + 1)][:]
    pred = np.argmax(test_meas, axis=0)
    exp = np.argmax(truth, axis=0)
    test_matrix = np.zeros((6, 6))
    for k in range(6):
        test_matrix[k] = cmatrix(exp,k,pred)

    fig, ax = plt.subplots(figsize=(2.1,2.1))
    plt.imshow(test_matrix, cmap='Blues')
    for (j,i),label in np.ndenumerate(test_matrix):
        if i==j:
            ax.text(i,j,int(label),ha='center',va='center', color='white')
        else:
            ax.text(i,j,int(label),ha='center',va='center')
    for j in range(6):
        ax.text(j-.25, 6, vowel_labels[j])
        ax.text(-1.25, j, vowel_labels[j])
    ax.text(2.5, 7, 'Predicted', ha='center', va='center')
    ax.text(-2, 2.5, 'Expected', va='center', ha='center', rotation=90)
    overall_accuracy = np.sum(pred==exp)/pred.size*100
    title_str = 'Test Accuracy: %s' % (np.round(overall_accuracy, 1))
    plt.title(title_str + r'%', fontsize=7)
    plt.axis('off')
    plt.tight_layout()
    plt.show()