#!/usr/bin/python3

# *****************************************************************************
#   grad2[.py]
#   Description: a tool producing summarized output of VASP calculations
#
#   Copyright 2008-2012 Peter Larsson
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
# *****************************************************************************
#   Patch 2026-12-15 (R. Poteau): compatibility with the OUTCAR of VASP 6.5.1
#   - EDIFF, NELM and NIONS are now read line by line with regular expressions
#     (last occurrence). The INCAR echo written at the top of recent OUTCAR files
#     contains EDIFFG and NELM, which were matched first by grep and gave a
#     negative EDIFF (math domain error in log10) and a wrong NELM (65 for 650).
#   - Older OUTCAR files (no INCAR echo) give the same results as before.
# *****************************************************************************

import subprocess
import os
import sys
import math
import re
from optparse import OptionParser

def main():

    def last_value(lines, pattern, name):
    	"""Value captured by pattern on the last line that matches it.
    	
    	Reading the lines directly (instead of grepping and splitting) is robust to
    	the INCAR echo that recent VASP versions write at the top of the OUTCAR, and
    	to EDIFFG lines, which also contain the string EDIFF."""
    	value = None
    	for line in lines:
    		match = re.search(pattern, line)
    		if match:
    			value = match.group(1)
    	if value is None:
    		sys.stderr.write(FAIL + "Could not find " + name + " in the OUTCAR file." + ENDC + "\n")
    		sys.exit(1)
    	return value
    
    def get_number_of_atoms(lines):
    	return int(last_value(lines, r"NIONS\s*=\s*(\d+)", "NIONS"))
    
    def get_ediff(lines):
    	return float(last_value(lines, r"^\s*EDIFF\s*=\s*([-+0-9.eE]+)", "EDIFF"))
    
    # Some ANSI colors
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    
    # *****************************************
    #             Main program
    # *****************************************
    	
    parser = OptionParser()
    parser.add_option("-v","--verbose",dest="verbose",help="Print extra info",action="store_true")
    (options,args) = parser.parse_args()
    
    try:
    	outcar = open(args[0],"r")
    except IOError:
    	sys.stderr.write(FAIL)
    	sys.stderr.write("There was a problem opening the OUTCAR file. Does it exist at all?")
    	sys.stderr.write(ENDC+"\n")
    	sys.exit(1)
    
    if outcar != None:
    	outcarfile = args[0]
    	outcarlines = outcar.readlines()
    
    	#Find max iterations
    	nelmax = int(last_value(outcarlines, r"^\s*NELM\s*=\s*(\d+)", "NELM"))
    	natoms = get_number_of_atoms(outcarlines)
    	ediff = math.log10(get_ediff(outcarlines))
    
    	re_energy = re.compile("energy  without entropy=")
    	re_iteration = re.compile("Iteration")
    	re_timing = re.compile("LOOP:")
    	re_force = re.compile("TOTAL-FORCE")
    	re_mag = re.compile("number of electron")
    
    	lastenergy = 0.0
    	energy = 0.0
    	steps = 1
    	iterations = 0
    	cputime = 0.0
    	totaltime = 0.0
    	dE = 0.0
    	magmom = 0.0
    	spinpolarized = False
    	#average = 0.0
    	#maxforce = 0.0
    
    	i = 0
    	for line in outcarlines:
    			
    		if re_iteration.search(line):
    			iterations = iterations + 1
    			
    		if re_force.search(line):
    			# Calculate forces here...
    			forces = []
    			magnitudes = []
    			for j in range(0,natoms):
    				parts = outcarlines[i+j+2].split()
    				x = float(parts[3])
    				y = float(parts[4])
    				z = float(parts[5])
    				forces.append([x,y,z])
    				magnitudes.append(math.sqrt(x*x + y*y + z*z))
    				
    			average = sum(magnitudes)/natoms
    			maxforce = max(magnitudes)
    
    		if re_mag.search(line):
    		 	parts = line.split()
    		 	if len(parts) > 5 and parts[0].strip() != "NELECT":
    		 		spinpolarized = True
    		 		magmom = float(parts[5])
    
    		if re_timing.search(line):
    			cputime = cputime + float(line.split()[6])/60.0
    						
    		if re_energy.search(line):
    			lastenergy = energy
    			energy = float(line.split()[6])
    			dE = math.log10(abs(energy-lastenergy+1.0E-12))
    
    			# Construct output string
    			try:
    				stepstr = str(steps).rjust(4)
    				energystr = "Energy: " + ("%3.6f" % (energy)).rjust(12)
    
    				logdestr = "Log|dE|: " + ("%1.3f" % (dE)).rjust(6)					
    				iterstr = "SCF: " + ("%3i" % (iterations))
    				avgfstr="Avg|F|: " + ("%2.3f" % (average)).rjust(6)
    				maxfstr="Max|F|: " + ("%2.3f" % (maxforce)).rjust(6)
    				timestr="Time: " + ("%3.2fm" % (cputime)).rjust(6)
    			except NameError:
    				print ("Cannot understand this OUTCAR file...try to read ahead")
    				continue
    
    			if iterations == nelmax:
    				sys.stdout.write(FAIL)
    				#print "         ^--- SCF cycle reached NELMAX. Check convergence!"
    
    			if (dE < ediff):
    				sys.stdout.write(OKGREEN)
    
    			if spinpolarized:
    				magstr="Mag: " + ("%2.2f" % (magmom)).rjust(6)
    				print ("%s  %s  %s  %s  %s  %s  %s  %s" % (stepstr,energystr,logdestr,iterstr,avgfstr,maxfstr,magstr,timestr))
    			else:
    				print ("%s  %s  %s  %s  %s  %s  %s" % (stepstr,energystr,logdestr,iterstr,avgfstr,maxfstr,timestr))
    
    			sys.stdout.write(ENDC)
    
    			steps = steps + 1
    			iterations = 0
    			totaltime = totaltime + cputime
    			cputime = 0.0
    	
    		i = i + 1

if __name__ == "__main__":
    main()
