# capacitor_optimize
Try to optimize coil and capacitors to cost less

This is a script written to calculate from a basic RLC circuit with an IGBT switch and a diode or IGBT as freewheel, how much capacitance would be needed in order to meet a certain flat-top current time

The current would be ramped to the setpoint, at which point the voltage has decreased on the bank, we then use the remaining charge until the voltage has dipped too low to maintain a setpoint current and then we can say how much flat-top time we get from a certain bank config.

These configs can be parallel or series and this script also has functions to derive coil parameters from the dimenstions and amount of turns and such. 

Good luck to all!