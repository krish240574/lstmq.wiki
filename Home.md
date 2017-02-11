#Plain old LSTM code, explained...

LSTM - Long, short-term memory. A flavour of recurrent neural networks, modified in order to beat the vanishing gradient problem. Simply put, as the derivative of error/loss gets passed back through the neural network(backpropogation), multiplication occurs at each step. And with each multiplication, the gradient/derivative shrinks, rendering it useless beyond a point. 
Here is a step-by-step breakup of the code implementing a LSTM. The test cae in question is the following - given a sequence of text, predict the next character in the sequence. Roughly, the LSTM does this as follows :  
