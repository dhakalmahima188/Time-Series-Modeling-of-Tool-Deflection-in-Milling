import numpy as np
import matplotlib.pyplot as plt
import matplotlib

from scipy.signal import find_peaks, coherence
from collections.abc import Iterable


def calculate_frf(time: Iterable, response: Iterable, impulse: Iterable, plot_suptitle: str = "FRF", response_offset: float = 0, frf_multiplication_factor: float = 1e3,
                  window_seconds: float = 0.5, prepend: float = 0.1, plot_frf: bool = True, plot_identified_peaks: bool = False, plot_identified_portions: bool = False, integrate_response: bool = False):
    matplotlib.use('QtAgg')

    dt = np.mean(np.diff(time))
    frequency = 1.0 / dt
    prepend = int(prepend / dt)
    window_length = int(window_seconds / dt) + prepend
    time_portion = np.arange(window_length) * dt

    response_offset = int(response_offset // dt)
    if response_offset > 0:
        response = response[response_offset:]
        impulse = impulse[:-response_offset]
        time = time[:-response_offset]

    peak_pos = find_peaks(impulse, height=10, distance=10000)[0]

    # filter close hits
    peak_diff = np.where(np.diff(peak_pos) < window_length)[0]
    indices_to_remove = np.unique(np.concatenate((peak_diff, peak_diff + 1)))
    peak_pos = np.delete(peak_pos, indices_to_remove)

    if plot_identified_peaks:
        plt.plot(impulse)
        plt.plot(peak_pos, impulse[peak_pos], marker='x', color='red', ls='')
        plt.title('Impulse-signal with identified peaks')
        plt.show()

    hits = []

    for peak_nr, peak in enumerate(peak_pos):
        hits.append({
            'time': time_portion,
            'impulse': impulse[peak - prepend:peak - prepend + window_length],
            'response': response[peak - prepend:peak - prepend + window_length],
        })

        if plot_identified_portions:
            fig, axs = plt.subplots(2, sharex=True)
            axs[0].set_title(f'Impulse Peak {peak_nr + 1}/{len(peak_pos)}')
            axs[0].plot(hits[-1]['time'], hits[-1]['impulse'])
            axs[1].set_title('System Response')
            axs[1].plot(hits[-1]['time'], hits[-1]['response'])
            plt.show()

    if plot_frf:
        fig, axs = plt.subplots(3, 2)
        fig.set_size_inches(15, 8)
        fig.suptitle(plot_suptitle)
        axs = axs.flatten()
        ax_response, ax_coherence, ax_impulse, ax_FRF_amplitude, ax_FImpulse, ax_FRF_phase = axs

        ax_impulse.sharex(ax_response)
        ax_FRF_phase.sharex(ax_coherence)
        ax_FRF_amplitude.sharex(ax_FRF_phase)

        ax_response.set_title('Response')
        ax_response.set_xlabel('s')

        ax_impulse.set_title('Impulse')
        ax_impulse.set_xlabel('s')
        ax_impulse.set_ylabel('N')

        ax_FRF_phase.set_title('FRF Phase')
        ax_FRF_phase.set_xlabel('frequency')

        ax_FRF_amplitude.set_title('FRF Amplitude')

        ax_FImpulse.set_title('F(Impulse)')
        ax_FImpulse.set_xlabel('frequency')

        ax_coherence.set_title('Coherence')

        for ax in axs:
            ax.grid()

    frequencies = np.fft.rfftfreq(len(hits[0]['impulse']), hits[0]['time'][1] - hits[0]['time'][0])
    FRFs = []
    FImpulses = []
    responses = []
    impulses = []
    coherences = []

    for hit in hits:
        FImpulse = np.fft.rfft(hit['impulse'])
        FResponse = np.fft.rfft(hit['response'])

        if integrate_response:
            omega = np.fft.rfftfreq(len(hit['response']), dt) * 2. * np.pi * 1j
            FResponse[1:] = FResponse[1:] / omega[1:]**2

        FImpulse[0] = 0.0
        FResponse[0] = 0.0

        FRF = FResponse / FImpulse * frf_multiplication_factor
        FRF[np.abs(FImpulse) < 10] = 0.0

        coherence_frequencies, coherence_ = coherence(hit['impulse'], hit['response'], fs=frequency, nperseg=len(hit['impulse'])//10, window="hamming", detrend=None)

        FRFs.append(FRF)
        FImpulses.append(FImpulse)
        responses.append(hit['response'])
        impulses.append(hit['impulse'])
        coherences.append(coherence_)

        if plot_frf:
            ax_response.plot(hit['time'], hit['response'])
            ax_impulse.plot(hit['time'], hit['impulse'])
            ax_FImpulse.plot(frequencies, np.abs(FImpulse))
            ax_FRF_amplitude.plot(frequencies, np.abs(FRF))
            ax_FRF_phase.plot(frequencies, np.angle(FRF))
            ax_coherence.plot(coherence_frequencies, coherence_)

    if plot_frf:
        ax_response.plot(hits[0]['time'], np.mean(np.asarray(responses), axis=0), ls='--', color='red', label='mean')
        ax_impulse.plot(hits[0]['time'], np.mean(np.asarray(impulses), axis=0), ls='--', color='red', label='mean')
        ax_FImpulse.plot(frequencies, np.abs(np.mean(np.asarray(FImpulses), axis=0)), ls='--', color='red', label='mean')
        ax_FRF_amplitude.plot(frequencies, np.abs(np.mean(np.asarray(FRFs), axis=0)), ls='--', color='red', label='mean')
        ax_FRF_phase.plot(frequencies, np.angle(np.mean(np.asarray(FRFs), axis=0)), ls='--', color='red', label='mean')
        ax_coherence.plot(coherence_frequencies, np.mean(np.asarray(coherences), axis=0), ls='--', color='red', label='mean')

        ax_response.legend(loc='upper right')
        ax_impulse.legend(loc='upper right')
        ax_FImpulse.legend(loc='upper right')
        ax_FRF_amplitude.legend(loc='upper right')
        ax_FRF_phase.legend(loc='upper right')
        ax_coherence.legend(loc='upper right')

        ax_FRF_phase.set_xlim([0, 15000])
        plt.tight_layout()
        plt.get_current_fig_manager().window.showMaximized()
        plt.show()

    return frequencies, np.mean(np.asarray(FRFs), axis=0)
