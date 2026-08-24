#!/usr/bin/python
'''
 You can use this script with python 3(.6.x) to plot your atomic structure and its bonds within your preferred range.
 This is a POSCAR-reading variant of the original XYZ-based script.
 Tip #0: In order to remove C-H bonds from your plot, choose "vmin > 1.1", also H atoms are to be plotted with a white marker by default.
 It's only been tested on smaller/aromatic systems, so be careful and in case of running into trouble please send me an email. Go science!
 Shayan Edalatmanesh (shyn.ein@gmail.com)
'''

import os
import numpy as np
import math
import matplotlib as mpl
# mpl.use('Agg') # Force matplotlib to not use any Xwindows backend. ## !!! important for working on clusters !!!!
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import matplotlib.cm as cmx
# import cmocean   # a set of standard colormaps - needs to be installed separately
#===========================================================================================================
# This part is defined by user
# Assuming structure is periodic along the X (/Y) axis:

fname = 'POSCAR'  # The name of (and the path to) your POSCAR/CONTCAR file
vmin = 1.20      # color bar min
vmax = 1.50      # color bar max
bondWeight = 6   # Thickness of the bonds:
showLengths = True    # Bond length values to be printed on top of each bond? (True/False)
blFont = 12      # fontsize
#===========================================================================================================

def readPOSCAR(path):
    '''
    VASP POSCAR/CONTCAR reader.
    Returns cartesian coordinates (Angstrom) as a numpy array (N,3)
    and a list of per-atom element symbols, in file order.
    '''
    with open(path, 'r') as f:
        lines = [l.rstrip('\n') for l in f.readlines()]

    # line 0: comment (ignored)
    scale = float(lines[1].split()[0])

    lattice = np.array([
        [float(x) for x in lines[2].split()[:3]],
        [float(x) for x in lines[3].split()[:3]],
        [float(x) for x in lines[4].split()[:3]],
    ])
    # negative scale means it's a target volume, not a linear scale factor
    if scale < 0:
        vol = abs(np.linalg.det(lattice))
        scale = (abs(scale) / vol) ** (1.0 / 3.0)
    lattice = lattice * scale

    idx = 5
    species_tokens = lines[idx].split()
    # VASP5 has a species-name line before the counts line; VASP4 does not.
    if all(conversion(tok) for tok in species_tokens):
        # This is actually the counts line -> no species names given (VASP4 style)
        species_names = None
        counts = [int(tok) for tok in species_tokens]
    else:
        species_names = species_tokens
        idx += 1
        counts = [int(tok) for tok in lines[idx].split()]

    if species_names is None:
        # Fallback: label everything 'X' if the file doesn't name species
        species_names = ['X'] * len(counts)

    elements = []
    for name, c in zip(species_names, counts):
        elements += [name] * c

    idx += 1
    # Optional 'Selective dynamics' line
    if lines[idx].strip()[0].upper() == 'S':
        idx += 1

    coordMode = lines[idx].strip()[0].upper()  # Direct or Cartesian
    idx += 1

    n_atoms = sum(counts)
    coords = np.zeros((n_atoms, 3))
    for i in range(n_atoms):
        parts = lines[idx + i].split()[:3]
        coords[i] = [float(x) for x in parts]

    if coordMode == 'D':
        cart = coords.dot(lattice)
    else:
        cart = coords * scale

    return cart, elements


def findBonds(rmin, rmax):
    rm = float(rmin)
    rr = float(rmax)
    bonds = []
    radiz = []
    n = len(xs)
    for i in np.arange(n):
        for j in np.arange(i):
            dx = xs[j] - xs[i]
            dy = ys[j] - ys[i]
            dz = zs[j] - zs[i]
            r = math.sqrt(dx * dx + dy * dy + dz * dz)
            if (r < rr) and (rm < r):
                bonds.append((i, j))
                radiz.append(r)
    return bonds, radiz


def plotBonds(bb):
    for (q1, q2) in bb:
        dx = xs[q2] - xs[q1]
        dy = ys[q2] - ys[q1]
        dz = zs[q2] - zs[q1]
        r = math.sqrt(dx * dx + dy * dy + dz * dz)
        rnd = round(r, 2)
        cmap = plt.cm.jet
        cNorm = colors.Normalize(vmin=vmin, vmax=vmax)
        scalarMap = cmx.ScalarMappable(norm=cNorm, cmap=cmap)
        colorVal = scalarMap.to_rgba(r)
        plt.arrow(xs[q1], ys[q1], xs[q2] - xs[q1], ys[q2] - ys[q1], head_width=0.0, head_length=0.0, fc='none',
                  color=colorVal, lw=bondWeight, ls='-', alpha=0.99)
        if (showLengths == True):
            plt.text((xs[q1] + dx / 2) - 0.4, (ys[q1] + dy / 2) + 0.1, str(rnd), fontsize=blFont, fontweight='bold',
                     bbox=props)


def pltcolor(lst):
    cols = []
    for l in lst:
        if l == 'C':
            cols.append('dimgrey')
        elif l == 'H':
            cols.append('w')
        elif l == 'Au':
            cols.append('goldenrod')
        else:
            cols.append('g')
    return cols

def conversion(num):
    try:
        num = float(num)
        return True
    except Exception:
        return False


#===========================================================================================================
# Flow starts here:

cart, elements = readPOSCAR(fname)
xs = cart[:, 0]
ys = cart[:, 1]
zs = cart[:, 2]
data = np.array(elements).reshape(-1, 1)  # kept as (N,1) to match original data[:,0] usage

print("X: min & max: ", min(xs), max(xs))
print("Y: min & max: ", min(ys), max(ys))
print("POSCAR file read, now proceeding with the calculations.")

# Framing details
xStart = min(xs) - 1.5
xStop = max(xs) + 1.5
yStart = min(ys) - 1.5
yStop = max(ys) + 1.5

deltaX = max(xs) - min(xs)
deltaY = max(ys) - min(ys)

bonds, radiz = findBonds(vmin, vmax)
print("Total no. of bonds: ", len(radiz))

print("Average bond length: ", sum(radiz) / len(radiz), " (Ang)")

numbers = [float(num) for num in radiz if conversion(num)]
minim = 99999999999999
maximum = -99999999999999
if numbers:
    if max(numbers) > maximum:
        maximum = max(numbers)
    if min(numbers) < minim:
        minim = min(numbers)

print("The shortest bond: " + str(minim))
print("The longest bond: " + str(maximum))

smallRadiz = [x for x in radiz if x <= 1.3]
if len(smallRadiz) == 0:
    print("No triple bonds were found!")
else:
    print('I have found', len(smallRadiz), 'triple bonds.')
    print('The triple bonds are:', smallRadiz)
    print("Average length of the triple bonds (Ang) = ", sum(smallRadiz) / len(smallRadiz))

#===========================================================================================================
# Plotting section:

print(" Working on output files, please wait... ")
fname2 = os.path.splitext(fname)[0]
fig = plt.figure(figsize=(deltaX / 2, deltaY / 2))
plt.subplot(1, 1, 1)
plt.xlim(xStart, xStop)
plt.ylim(yStart, yStop)
plt.xticks([])
plt.yticks([])
cols = pltcolor(data[:, 0])
plt.scatter(xs, ys, zorder=1, marker='o', alpha=1.0, facecolors=cols, edgecolors=cols)
props = dict(boxstyle='round', facecolor='none', edgecolor='black', alpha=0.01)
plotBonds(bonds)
ax = fig.add_axes([0.92, .12, .02, .75])
cmap = plt.cm.jet
cNorm = colors.Normalize(vmin=vmin, vmax=vmax)
cbar = mpl.colorbar.ColorbarBase(ax, cmap=cmap, norm=cNorm)
cbar.ax.tick_params(labelsize=25)
#===========================================================================================================
# Saving the output:
print("Saving the output image as: ", fname2 + "_.png")
plt.savefig(fname2 + ".png", format='png', dpi=600)
plt.show()
plt.close()
print("ALL DONE!")