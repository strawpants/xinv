## Author: Kiana Karimi, s.karimi@utwente.nl Sep 2026

import numpy as np
import xarray as xr
import xinv
from xinv.linalg.inplace import mirror_symmetric, cholesky_inplace,dpotri_inplace,dsymm_inplace
from xinv.core.attrs import islower
from xinv.neq.neq import assemble

def createW(N,Phi,alpha=1,sigma0=1):

    """ Compute the posteriori regularization matrix (dense_filter_matrix)
    W = (N + alpha Phi)^{-1} N


    build a new normal equation system with the following components:
    new right hand side: full copy of N
    new normal matrix: N
    to which we will add the regularization matrix: alpha Phi
    we can then obtain the posteriori regularization matrix W by solving the new system
    If a apriori sigma0 of N is provided the alpha is first scaled with alpha'=sigma0^2* alpha 
    """
    darhs=N.xi.deepcopy()
    # mirror symmetric N (inplace) and use it as a new right hand side 
    darhs=mirror_symmetric(darhs).rename({darhs.dims[1]:darhs.dims[0]+"filt_"})
    
    # create a new normal system from the components
    dsneq=assemble(N=N,rhs=darhs)
    if sigma0 != 1:
        alpha=alpha*np.power(sigma0,2)
    #regularize and solve to obtain the filter matrix W
    daW=dsneq.xi.reg(Phi,alpha=alpha).xi.solve().solution

    #swop dimension names
    daW=daW.rename({daW.dims[0]:daW.dims[0]+"filt",daW.dims[1]:daW.dims[0]})
    daW.attrs['xinv_description']="Post-Filter regularization matrix"
    
    return daW


def applyW(daW,dasol,reusedim=False):
    """
        Apply a filter matrix to a solution/data vector and tidy up the dimension names
    """
    
    daout=xr.dot(daW,dasol,dim=dasol.dims[0])
    if reusedim:
        daout=daout.rename({daW.dims[0]:daW.dims[1]})
    return daout
