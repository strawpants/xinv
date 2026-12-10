import pytest
import xarray as xr
import numpy as np
from xinv import *
import os
from xinv.core.tools import find_ilocs
from xinv.core.attrs import find_xinv_coords,xinv_tp,xinv_st,find_neq_components
from xinv.core.exceptions import XinvIllposedError
from xinv.neq.regularize import getTikhonov
from xinv.neq.postfilter import createW,applyW
from fixtures import neqbase

@pytest.mark.parametrize("neqbase",["ill posed"],indirect=True)
def test_tikhonov(neqbase):
    """
        Test a Tikhonov regularization on an ill-posed system     
    """
    

    try:
        neqbase.xi.solve()
        assert False
    except XinvIllposedError:
        # failed succesfully
        assert True 
    # Create a Tikhonov regularization matrix on a subset of the parameters
    dstik=getTikhonov(poly2=[0])

    
    
    try:
        dstik2=dstik.xi.as_group(poly2='xinv_unk')
        neqbasereg=neqbase.xi.reg(dstik2,alpha=1e3)
        assert False
    except:
        #We expect to land here because the systems are not consistent
        assert True
    
    #this one should be fine
    neqbasereg=neqbase.xi.reg(dstik,alpha=1e3)


    #we should now be able to solve the system
    dssolv=neqbasereg.xi.solve()
    # Check if the results make sense (constraint values should be close to zero)
    assert np.allclose(dssolv.solution.sel(poly2=0),0)

@pytest.mark.parametrize("neqbase",["simple"],indirect=True)
def test_postfilter(neqbase):
    """
        Use a postfilter approach to test a Tikhonov regularization on a nornal equation system  
    """
    
    alpha=1e3    
    
    # Create a Tikhonov regularization matrix on a subset of the parameters 
    # constraint 3rd degree polynomial term only
    dstik=getTikhonov(poly=[0])
    
    #create a 
    
    # Solve by regularization
    neqbasereg=neqbase.xi.reg(dstik,alpha=alpha)
    #we should now be able to solve the system
    dssolv=neqbasereg.xi.solve()


    #Also solve by postfilter method
    ds_unreg=neqbase.xi.solve()
    
    daW=createW(neqbase.N,dstik,alpha=alpha,sigma0=neqbase.sigma0[0].item())
    da_regpost=applyW(daW,ds_unreg.solution,reusedim=True)


    # Check if the results make sense (post filter results should equal the directly regularized version)
    assert np.allclose(da_regpost,dssolv.solution)

    # also check whether the degree 0 polynomial are significantly different
    assert not np.allclose(da_regpost[0,:],ds_unreg.solution[0,:])


