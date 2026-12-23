import streamlit as st

st.title("About these forecasts")
st.markdown(
    """
**What is forecast?** The typical *listing* (asking) price for each US state and DC, 12 months ahead, from
[Realtor.com](https://www.realtor.com/research/data/) county data. Each state's price combines its counties' median
listing prices weighted by how many homes are listed, so large markets count more than small ones. Implausible county
values (prices more than 3x higher or lower than the county's past year, or medians of fewer than 5 listings) are left
out. The US figure weights each state by its number of active listings.

**How?** The forecast starts from each state's recent price level and applies the seasonal pattern prices usually
follow, such as higher asking prices in early summer than in winter. It does not assume that recent growth will
continue. We also tested a deep-learning model that uses mortgage rates, unemployment, inflation, building permits and
population. It was less accurate, so it is not used; it can only take over by beating this method on data it has never
seen.

**How it is checked.** Every month the method is replayed at 36 past dates using only the prices known up to then, and
compared with simple guesses such as "same month last year". The most accurate method is published. Published forecasts
are also scored once the real prices arrive. See *Model & data quality*.

**How to read the range.** The shaded band shows how far off the method has been in the past. It is set so that at
least about 80% of actual prices should fall inside. It is an estimate of uncertainty, not a guarantee.

**Limitations.** This is a picture of what usually happens, so it cannot foresee turning points such as a sudden change
in mortgage rates or a recession. Its errors were two to three times larger during
the 2021-2022 price boom. Listing
prices differ from sale prices, and state figures hide large local differences. Use these forecasts as one input among
many. **This is not financial advice.**
    """
)
