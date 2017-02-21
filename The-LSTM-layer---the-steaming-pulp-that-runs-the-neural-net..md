
The LSTM layer does the following:
- At step t, based on the output of the LSTM later at time t-1, computes output(LSTMH)
- Updates cell states(LSTMCT), using values computed for input, output and forget gates.

Here is how the values for the input, output and forget gate values are calculated:

        LSTMFW[]
            / This computation for step T depends on LSTMH[T-1]
            T:LSTMT;  H:"f"$LSTMH[T-1];
            / LWH is initialized as follows: LWH:((HSZ,HSZ)#SAMPLER[MASTER;1000];
            / HSZ - hidden layer size. SAMPLER[] samples from a Gaussian distribution of mean 0 stdev 1.0
            / LWX is initialized as follows: LWX:((HSZ,ESZ)#SAMPLER[MASTER;1000];
            / ESZ - size of input/embedding layer = VOCAB_SIZE
            / Calculate input gate value 
            ki:sigmoid[((LWH[0]$H)+(LWX[0]$XT)+LB[0])];
            / Calculate forget gate value 
            kf:sigmoid[((LWH[1]$H)+(LWX[1]$XT)+LB[1])];
            / Calculate output gate value 
            ko:sigmoid[((LWH[2]$H)+(LWX[2]$XT)+LB[2])];
            / Calculate value for cell state update 
            ku:tanh[(LWH[3]$H)+(LWX[3]$XT)+LB[3]];
            
            / Update cell state using all gate values computed above
            / Note the usage of LSTMC[T-1] - cell state from T-1 here.
            TMPCT:tanh[(raze ki*ku)+(raze kf)*LSTMC[T-1]];
            / Store LSTMC and LSTMCT
            LSTMC::(LSTMC, enlist TMPC);
            LSTMCT::(LSTMCT, enlist TMPCT);
            / Calculate LSTMH and store it
            TMPH:ko*TMPCT;
            LSTMH::(LSTMH, enlist TMPH);

An explanation of what the various gates do, is in order. The LSTM has an input, output and forget gate. Here is what each one of them does:
- Input
The input computation takes LWH[0], H, LWX[0], XT and LB[0]. Input gate value is computed as: 

        ki:sigmoid[((LWH[0]$H)+(LWX[0]$XT)+LB[0])] 

The sigmoid function keeps the value of the input gate between 0 and 1. This input gate value is combined with the following:

- Forget 

        The forget gate decides whether to "remember" or "forget" values in the cell state, a value of 1 means remember, a value of 0 means to forget. 
        kf:sigmoid[((LWH[1]$H)+(LWX[1]$XT)+LB[1])]

- Output

        ko:sigmoid[((LWH[2]$H)+(LWX[2]$XT)+LB[2])]

- A cell update value, a tanh non-linearity 

        ku:tanh[(LWH[3]$H)+(LWX[3]$XT)+LB[3]] 

Together, they yield a cell update such as:

        TMPCT:tanh[(raze ki*ku)+(raze kf)*LSTMC[T-1]]

Finally, to output values, LSTMH - these are calculated as follows:

       TMPH:ko*TMPCT

The above value of output is a (1,HSZ) vector. 

Now to explain why the input, output and forget gates are needed at all. 
## LSTM unfolded in time - need to elaborate on BPTT. 

Notice that, very closely bound to the idea of a LSTM is that of a sequence. A sequence, loosely put, is something that occurs based on time, at regular or irregular intervals. For the LSTM, the concept of time is of great essence. What happens inside the LSTM is that the output at time t is passed as input to the LSTM as input at time t+1, the output at t+1 as input to t+2 and so on...effectively, if one unrolls the LSTM in time, one could look at it as a set of , each processing input at one point in time. The first MLP takes input at time t=1, the next at t=2, and so on.

Being able to associate an input to an output, and remember the association across time is one of the strengths of a RNN/LSTM, that distinguishes it from other neural networks, that don't incorporate time into their processing. However, in a regular RNN, the association gets blurry as time passes, owing the "forgetfulness" of the neurons, induced by vanishing or exploding gradients. To mitigate this problem, the input, output and forget gates open and close, either storing or nulling values inside each neuron, deciding whether to remember or forget values. 

## The need for a forget gate explained 
In a RNN, consider a continual input stream. After a considerable number of epochs, cell states grow uncontrollably, exploding out of bounds. This causes the squashing function, namely the sigmoid at the output to saturate, which would, in turn, cause the derivatives of errors to vanish. (Error derivatives are invaluable for back-propagation, a mechanism for course correction inside a neural network). This would cause the cell output(LSTMH) to equal the output gate activation(ko), effectively degenerating the neuron's ability to function as a memory. 

An elegant solution is to use a forget gate, one that facilitates gradual decay of cell states, effectively clearing away states that are outdated and therefore useless. Hence the calculation of kf and its inclusion into the calculation of both cell state and output. 

All of the above computation is part of the **forward propagation** step, where inputs are accepted into the LSTM and churned in with past outputs and weights, to compute outputs, which act as input for the next time tick. 





     
        




