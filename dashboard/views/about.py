import streamlit as st
from dashboard.common import api_url

st.title("About these forecasts")
st.markdown(
    """
**What is forecast?** The typical *listing* (asking) price for each US state and DC, 12 months ahead, from
[Realtor.com](https://www.realtor.com/research/data/) county data. Each state's price combines its counties' median
listing prices weighted by how many homes are listed, so large markets count more than small ones. Implausible county
values (prices that jump more than 3x in a month, or medians of fewer than 5 listings) are left out. The US figure
weights each state by its number of active listings.

**How?** A Temporal Fusion Transformer (a deep-learning time-series model) trained on monthly listing data,
mortgage rates (Freddie Mac), unemployment and inflation (FRED), building permits, and Census population data
(each month only uses figures that had been published by then).

**How it is checked.** Every month a new model is trained without the most recent year of data and tested on
that year, which it has never seen. It must beat simple "same month last year" and "no change" guesses, and the
current model by at least 2%, before it replaces anything. The deployed model is then retrained on all data. Past
forecasts are also scored against what actually happened; see *Model & data quality*.

**How to read the range.** The shaded band is the model's 10%–90% range, widened (calibrated) so that about 80% of
actual prices fell inside it when tested on unseen data. *Model & data quality* shows how often it has really held.
It is an estimate of uncertainty, not a guarantee.

**Limitations.** Listing prices differ from sale prices; state figures hide large local differences; and
sudden shocks (rate changes, recessions) are not foreseeable from past data. Over short periods the model has not
always beaten the simple "same month last year" guess. Use these forecasts as one input among many — **this is not
financial advice.**
    """
)
st.caption(f"Data API: {api_url()}/docs")
