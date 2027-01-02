# spectra calculations

# builtin modules
import os
import time

import matplotlib.pyplot as plt
from numpy import pi
from pathos.multiprocessing import ProcessingPool as PPool

from ebands import *
from green import *


ncpus = len(os.sched_getaffinity(0))
npool = ncpus if ncpus else 2


class Spectra:
    """
    Spectra stuff
    """

    def __init__(self, system, gamma=None):
        self.system = system  # a TBA system as defined in tba.py
        self.gamma = gamma if gamma else 0.02
        self.Eall, self.Evecs = self.get_Eigs()
        self.Emin = self.get_Eigs()[0].min() - 0.1  # fudge factor
        self.Emax = self.get_Eigs()[0].max() + 0.1
        self.green = Green(system, self.gamma)


    def get_Eigs(self, Nk=100):
        cell = self.system.crystal
        X, Y = cell.get_kpoints(Nk=Nk)

        if self.system.rank == 1:
            Eall = self.system.make_Eall1(X, Y)
            Evecs = None
        else:  # multi band
            Eall = make_Eall(X, Y, self.system.Ematrix)
            Eall.flatten()
            Evecs = get_Evecs(X, Y, self.system.Ematrix)
        return Eall, Evecs


    def histogram_of_states(
        self, Nk=200, Nbin=100, ax=None, iband=None, plot_Emin=None, plot_Emax=None, isSaveFig=False
    ):
        """
        Calculate densitity of states (DOS) via histogram of energies
        """
        plot_Emin = self.Emin if plot_Emin is None else plot_Emin
        plot_Emax = self.Emax if plot_Emax is None else plot_Emax

        Eall, _ = self.get_Eigs(Nk=Nk)

        if iband is not None:
            eflat = Eall[iband].flatten()  # plt.hist needs a flat array it seems
        else:
            eflat = Eall.flatten()  # plt.hist needs a flat array it seems

        if ax:  # plotting alongside 3d cuts
            ax.axhline(self.system.eFermi, color="k", ls="--")
            ax.title.set_text("DoS")
            n, bins, patches = ax.hist(eflat, bins=Nbin, density=True, orientation="horizontal")
            ax.set_ylim(plot_Emin, plot_Emax)
            ax.set_yticks([], [])
            ax.set_xticks([], [])
        else:  # regular plot
            n, bins, patches = plt.hist(eflat, bins=Nbin, density=True)
            plt.xlabel("Energy levels")
            plt.ylabel("Histogram")
            plt.title("Histogram of states")
            if isSaveFig:
                plt.savefig(self.__name__ + "_histogram_of_states.png")
            plt.show()


    def spectral_weight_v2(self, omg, kx, ky, iorb=None):
        return self.green.spectra(omg, kx, ky, iorb)


    def plot_spectra_along_kx_cut(
        self,
        Emin=-1,
        Emax=1,
        kmin=-pi,
        kmax=pi,
        kx=np.pi,
        iorb=None,
        isSaveFig=False,
        isReturnData=False,
        isPltShow=True,
        dkx=0,
    ):
        # plot along ky with kx constant
        lky = np.linspace(kmin, kmax, num=200)
        lkx = np.ones(len(lky)) * (kx - dkx)
        lomg = np.linspace(Emin, Emax, num=200)

        data = np.zeros((len(lkx), len(lomg)))

        kind = 0  # k index
        for ky in lky:
            data[kind, :] = [self.spectral_weight_v2(omg, kx - dkx, ky, iorb) for omg in lomg]
            kind += 1

        im = plt.imshow(
            data.T,
            cmap="jet",
            extent=[lky[0] / pi, lky[-1] / pi, lomg[0], lomg[-1]],
            aspect="auto",
            origin="lower",
        )
        plt.xlabel("ky/pi with kx=pi")
        plt.ylabel("$\omega$")
        plt.title(self.system.__name__)
        plt.colorbar()
        if isSaveFig:
            plt.savefig("out.png")
        if isPltShow:
            plt.show()
        if isReturnData:
            return data


    def plot_spectra_at_fermi_level(
        self,
        kmin=-pi,
        kmax=pi,
        iorb=None,
        isSaveFig=False,
        isReturnData=False,
        isPltShow=True,
        plot_all=True,
    ):

        # TODO replace with get_grid
        lky = np.linspace(kmin, kmax, num=200)
        lkx = np.linspace(kmin, kmax, num=200)
        X, Y = np.meshgrid(lkx, lky)

        self.gamma = 0.05

        if not plot_all or iorb is not None:  # plot tdos or a specific orbital
            f = lambda kx, ky: self.spectral_weight_v2(
                omg=self.system.eFermi, kx=kx, ky=ky, iorb=iorb
            )
            Z = np.vectorize(f)(X, Y)
            im = plt.imshow(
                Z,
                cmap="jet",
                extent=[lkx[0] / pi, lkx[-1] / pi, lky[0], lky[-1]],
                aspect="auto",
                origin="lower",
            )
            plt.xlabel("kx/pi")
            plt.ylabel("ky/pi")
            plt.title(self.system.__name__)
            plt.colorbar()
        else:
            norbitals = self.system.rank
            fsize = 6
            fig, axes = plt.subplots(1, norbitals, figsize=(fsize, int(fsize / norbitals)))
            for oind in range(norbitals):
                f = lambda kx, ky: self.spectral_weight_v2(
                    omg=self.system.eFermi, kx=kx, ky=ky, iorb=oind
                )
                Z = np.vectorize(f)(X, Y)
                im = axes[oind].imshow(Z, cmap="jet", aspect="equal")
                olabel = self.system.orbital_labels[oind]
                axes[oind].set_title(olabel, fontsize=14, fontweight="bold")
                axes[oind].set_xticks([])
                axes[oind].set_yticks([])
                axes[oind].set_xlabel("$kx/\pi$")
            axes[0].set_ylabel("$ky/\pi$")
            plt.tight_layout()

        if isSaveFig:
            plt.savefig("out.png")
        if isPltShow:
            plt.show()
        if isReturnData:
            return Z


    def sw_vec_kxy(self, omg, X, Y, iorb):
        # TODO also return orbital resolved dos
        vfunc = np.vectorize(
            lambda kx, ky: self.green.spectra(omg, kx, ky, iorb),
            otypes=[np.complex128],
        )
        return vfunc(X, Y).sum() / X.size


    def get_spectra_vs_omg_v2(self, plot_Emin, plot_Emax, iorb=None):
        # returns total DOS if iorb=None
        print("plot_Emin is:", plot_Emin)
        print("plot_Emax is:", plot_Emax)

        print("timing orb weight calculation")
        tic = time.perf_counter()
        Nw = int((plot_Emax - plot_Emin) / self.gamma)
        iw = 0
        aomg = np.linspace(plot_Emin, plot_Emax, Nw)  # freq array
        cell = self.system.crystal
        X, Y = cell.get_kpoints(Nk=100)
        lspectra = lambda omg: self.sw_vec_kxy(omg, X, Y, iorb)
        with PPool(npool) as p:
            spectra_vals = p.map(lspectra, aomg)
        # TODO also calculated orbital resolved dos
        ados = np.asarray(spectra_vals)
        toc = time.perf_counter()
        print(f"run time: {toc - tic:.1f} seconds")
        return aomg, ados


    def delta(self, Ek, omg):
        """Lorentzian broadenning"""
        return self.gamma / ((Ek - omg) ** 2 + self.gamma**2)


    def get_spectra_vs_omg_via_binning(self, plot_Emin, plot_Emax, iband):
        if iband is not None:
            eflat = self.Eall[iband].flatten()  # plt.hist needs a flat array it seems
        else:
            eflat = self.Eall.flatten()  # plt.hist needs a flat array it seems

        # Use binning or histograms to exponentially speed up DoS calculation
        orb_wgt = False
        print("plot_Emin is:", plot_Emin)
        print("plot_Emax is:", plot_Emax)
        Nw = int((plot_Emax - plot_Emin) / self.gamma)
        nedge = Nw * 3  # even 2x Nw seems to be sufficient
        hist, edges = np.histogram(eflat, nedge)
        dE = edges[1] - edges[0]
        nhist = sum(hist)
        ados = np.zeros(Nw)
        ados_orb = np.zeros((self.system.rank, Nw))
        iw = 0
        aomg = np.linspace(plot_Emin, plot_Emax, Nw)  # freq array
        for omg in aomg:
            dos = 0
            for ik in range(edges.size - 1):
                Ek = edges[ik]
                dos = dos + self.delta(Ek, omg) * dE * hist[ik]
            ados[iw] = dos / nedge / np.pi
            iw = iw + 1
        return aomg, ados


    def density_of_states(
        self,
        ax=None,
        iband=None,
        plot_Emin=None,
        plot_Emax=None,
        isSaveFig=False,
        orb_wgt=False,
        fast=True,
    ):
        """
        Calculate densitity of states (DOS) via histogram of energies
        """
        plot_Emin = self.Emin if plot_Emin is None else plot_Emin
        plot_Emax = self.Emax if plot_Emax is None else plot_Emax

        if orb_wgt and fast:
            print("Warning: orb_wgt isn't implemented within the fast algoritm")
            print("Disabling fast algorithm")
            fast = False

        if fast == True:
            aomg, ados = self.get_spectra_vs_omg_via_binning(
                plot_Emin=plot_Emin, plot_Emax=plot_Emax, iband=iband
            )
        else:
            aomg, ados = self.get_spectra_vs_omg_v2(plot_Emin, plot_Emax)

        if ax:  # plotting alongside 3d cuts
            ax.axhline(self.eFermi, color="k", ls="--")
            ax.title.set_text("DoS")
            # TODO
            # plt doesn't have orientation attribute unlike hist plot
            # somehow this needs to be fixed
            # transform trick didn't work
            ax.plot(aomg, ados)
            ax.set_ylim(plot_Emin, plot_Emax)
            ax.set_yticks([], [])
            ax.set_xticks([], [])
        else:  # regular plot
            plt.plot(aomg, ados)
            # also plot DoS contribution by each orbital
            if orb_wgt:
                # marker = itertools.cycle(('.','+', 'o', '*'))
                for iorb in range(self.system.rank):
                    aomg, ados = self.get_spectra_vs_omg_v2(plot_Emin, plot_Emax, iorb=iorb)
                    plt.plot(aomg, np.array(ados), marker="+", linestyle="")
            plt.legend(["Total"] + self.system.orbital_labels)
            plt.xlabel("Energy levels")
            plt.ylabel("Intensity")
            plt.title("Density of states")
            if isSaveFig:
                plt.savefig(self.__name__ + "_density_of_states.png")
            plt.show()

        # return aomg,ados,ados_orb
