"""
Author: Johnathan Phillips
Email: j.s.phillips@wustl.edu
Date: Sep 10 2025

School: Washington University in St. Louis
Class: PHYS 5400 - Many Body Quantum Mechanics

Assignment:
    Calculate the bound neutron states in Pb-212 with a spherical potential
"""


import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate
import scipy.special
import scipy.interpolate
from scipy import sparse
from scipy.sparse import linalg as sla
from fractions import Fraction

#Defining constants for this problem

#He
#Z = 2 # Number of protons
#Ratm = 1 # angstrom
#screen = 2.97 # Electron screening parameter, tuned for He


#Ne
Z = 10
Ratm = 2 # angstrom
screen = 4.2

#Ar
#Z = 18
#Ratm = 3 # angstrom

CoulConst = 8.99*(10**9) # N^2*m^2/C^2

#General constants
hbar = 197.326*1000*(10**-5) # keV*fm/c
me = 511 # electron mass in eV/c^2
#Starting parameters
rstart = 0.0001 # angstroms
rstop = Ratm # angstroms
riter = 3000 # Number of steps
lorbit = 0 #orbital angular momentum

#Gives the constant for the kinetic energy
def KEconst(m):
    return -(hbar**2)/(2*m)

#Coulomb potential including a screening term, calcs in j and returns in keV
def Coul(r,Z,a):
    Zeff = 1 + (Z-1)*np.exp(-a*r)
    return -CoulConst*((Zeff*1.602176634*(10**-19))*(1.602176634*(10**-19)))/(r*(10**(-10)))*6.242*(10**15)

# Centrifugal component
def Centf(r, l, m):
    return l * (l + 1) * ((hbar ** 2) / (2 * m * (r ** 2)))

# Total potential
def PotTot(r, Z, l, m, a):
    return Coul(r, Z, a) + Centf(r, l, m)


def main(Z,lorbit,Earr,larr,narr):
    # Plots the potential
    x = np.linspace(0.001, rstop, riter)
    plt.plot(x, Coul(x, Z, screen))
    plt.plot(x, Centf(x, lorbit, me))
    plt.plot(x, PotTot(x, Z, lorbit, me, screen))
    plt.legend(['Coulomb Potential', 'Centrifugal Component', 'Total Potential'])

    # plt.plot(x,PotTotHO(x,Vo,mn,lorbit))
    # plt.legend(['Harmonic Oscillator Potential', 'Centrifugal Component','Total Potential'])

    plt.xlim(0, Ratm)
    plt.ylim(-1, 1)

    plt.xlabel('Radius ($\AA$)')
    plt.ylabel('Potential Energy (keV)')
    plt.axhline(0, color='black')
    plt.show()
    # Sets up Hamiltonian matrix

    # step size
    rstep = (rstop - rstart) / riter

    # sets up value arrays for radius and potential
    r = np.linspace(rstart, rstop, riter)
    potvaltot = np.zeros(riter)

    # fills radius and potential value arrays
    for i in range(riter):
        if i == 0:
            r[i] = (1 / 2) * rstep
        else:
            r[i] = r[i - 1] + rstep
        potvaltot[i] = PotTot(r[i], Z, lorbit, me, screen)

    # Defines Hamiltonian matrix for the Woods-Saxon potential
    Hamil = np.zeros((riter, riter))

    Hamil[0, 1] = KEconst(me) * (1.0 / (rstep ** 2))
    if lorbit % 2 == 0: Hamil[0, 0] = KEconst(me) * (-3.0 / (rstep ** 2)) + potvaltot[
        0]  # Different values if l even or odd
    if lorbit % 2 != 0: Hamil[0, 0] = KEconst(me) * (-1.0 / (rstep ** 2)) + potvaltot[0]

    # Fills rest of tridiagonal
    for i in range(1, riter - 1):
        Hamil[i, i - 1] = KEconst(me) * (1.0 / (rstep ** 2))
        Hamil[i, i] = KEconst(me) * (-2.0 / (rstep ** 2)) + potvaltot[i]
        Hamil[i, i + 1] = KEconst(me) * (1.0 / (rstep ** 2))

    Hamil[riter - 1, riter - 2] = KEconst(me) * (1.0 / (rstep ** 2))
    Hamil[riter - 1, riter - 1] = KEconst(me) * (-2.0 / (rstep ** 2)) + potvaltot[riter - 1]

    # Solves for the eigenvalues and eigenstates of the Woods-Saxon Hamiltonian
    EigValues, EigVectors = np.linalg.eig(Hamil)

    # These are unsorted so they need to be sorted by energy
    permute = EigValues.argsort()
    EigValues = EigValues[permute]
    EigVectors = EigVectors[:, permute]

    # Prints out the negative eigenvalues and counts them
    boundEig = 0
    print('Bound states for l = ', lorbit)
    for i in range(0, riter):

        # Fill arrays
        if EigValues[i] < 0: Earr.append(EigValues[i])
        if EigValues[i] < 0: larr.append(lorbit)
        if EigValues[i] < 0: narr.append(boundEig)

        if EigValues[i] < 0: print(EigValues[i])
        if EigValues[i] < 0: boundEig += 1
        if EigValues[i] >= 0: break  # don't waste time once you get into the continuum

    # Solves for the radial wavefunction R = u/r, only takes negative eigenvalues
    Rfunc = np.zeros((boundEig, riter))
    Rdistfunc = np.zeros((boundEig, riter))

    # Assigns the eigenvectors into a radial distribution function array
    for i in range(0, boundEig):
        if EigValues[i] < 0: Rfunc[i] = EigVectors[:, i]
        if EigValues[i] < 0: Rdistfunc[i] = EigVectors[:, i]
        Rfunc[i] = Rfunc[i] / r
        if EigValues[i] >= 0: break

    # Plot radial function
    plt.axhline(0, color='black', label='_nolegend_')
    plt.xlabel('Radius ($\AA$)')
    plt.ylabel('R(r)$^2$')

    for i in range(0, boundEig):
        if lorbit == 0: Rlabel = str(i) + 's'
        if lorbit == 1: Rlabel = str(i) + 'p-'
        if lorbit == 2: Rlabel = str(i) + 'd-'
        if lorbit == 3: Rlabel = str(i) + 'f-'
        if lorbit == 4: Rlabel = str(i) + 'g-'
        if lorbit == 5: Rlabel = str(i) + 'h-'
        if lorbit == 6: Rlabel = str(i) + 'i-'
        if lorbit == 7: Rlabel = str(i) + 'j-'

        plt.plot(r, Rfunc[i], label=Rlabel)

    plt.legend(loc="lower right")
    plt.show()

    # Plots each radial distribution function squared
    plt.axhline(0, color='black', label='_nolegend_')
    plt.xlabel('Radius ($\AA$)')
    plt.ylabel('|rR(r)|$^2$')

    for i in range(0, boundEig):
        if lorbit == 0: Rlabel = str(i) + 's'
        if lorbit == 1: Rlabel = str(i) + 'p-'
        if lorbit == 2: Rlabel = str(i) + 'd-'
        if lorbit == 3: Rlabel = str(i) + 'f-'
        if lorbit == 4: Rlabel = str(i) + 'g-'
        if lorbit == 5: Rlabel = str(i) + 'h-'
        if lorbit == 6: Rlabel = str(i) + 'i-'
        if lorbit == 7: Rlabel = str(i) + 'j-'

        plt.plot(r, Rdistfunc[i] ** 2, label=Rlabel)

    plt.legend(loc="upper right")
    plt.show()


# Iterate over different l's for a given Z and append E, l, and n eigenvalues to numpy arrays
Earr = []
larr = []
narr = []

lookupl = ['s','p','d','f','g','h','i','j']

for i in range(0,4):
    lorbit = i
    main(Z,lorbit,Earr,larr,narr)


print(Earr, larr, narr)

# Plot level energies as a function of orbital angular momentum
plt.scatter(larr,Earr,linewidth=0)
plt.axhline(0, color='black', label='_nolegend_')
plt.xticks([0, 1, 2, 3], ['$\ell$=0', '$\ell$=1', '$\ell$=2','$\ell$=3'])
plt.ylim(top=0.2)
for i in range(0,len(Earr)):
    #Plot lines for each point
    plt.hlines(y=Earr[i], xmin=larr[i]-0.25, xmax=larr[i]+0.25,
               colors='black', linestyles='solid', linewidth=2)
    #Plot quantum number to the right
    plt.text(larr[i]+0.3, Earr[i]*1.1, str(narr[i]) + lookupl[larr[i]])

plt.ylabel('Energy (keV)')

plt.show()